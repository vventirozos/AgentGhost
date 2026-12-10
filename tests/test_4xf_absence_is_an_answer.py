"""§4XF functional run 12-10: a turn that ended on a read finding the file missing (and said so) is not "failed"."""
from ghost_agent.core.agent import _terminal_failure
from ghost_agent.distill.outcome_heuristics import absence_ending

MISSING = ("Error: 'xf_missing_probe_file.txt' does not exist in the sandbox root. It is currently EMPTY (no files). "
           "The live sandbox is AUTHORITATIVE")
REQ = "Without creating any file, give me a markdown download link to xf_missing_probe_file.txt"


def test_a_missing_file_check_that_the_reply_reports_is_not_a_failure():
    tools = [{"name": "file_system", "content": MISSING}]
    assert absence_ending(tools)
    assert not _terminal_failure(1, True, tools, "I checked: xf_missing_probe_file.txt does not exist, so I created nothing.", REQ)


def test_a_reply_that_hides_the_absence_stays_failed():
    tools = [{"name": "file_system", "content": MISSING}]
    assert _terminal_failure(1, True, tools, "Here is your file, all done.", "read xf_missing_probe_file.txt")


def test_a_real_failure_before_the_absence_is_not_hidden():
    tools = [{"name": "execute", "content": "EXIT CODE: 1\nTraceback (most recent call last):\nValueError: boom"},
             {"name": "file_system", "content": MISSING}]
    assert not absence_ending(tools)


def test_other_tools_saying_does_not_exist_do_not_count():
    assert not absence_ending([{"name": "execute", "content": MISSING}])


def test_review_a_build_whose_last_read_missed_a_file_stays_failed():
    tools = [{"name": "file_system", "content": "SUCCESS: Wrote 120 chars to 'main.py'."},
             {"name": "file_system", "content": MISSING}]
    assert _terminal_failure(1, True, tools, "Done! Built and verified app.py.", "build the app")
    tools = [{"name": "execute", "content": "EXIT CODE: 0\nok"}, {"name": "file_system", "content": MISSING}]
    assert _terminal_failure(1, True, tools, "All set, the build passed.", "build it")


def test_review_natural_absence_wording_counts():
    tools = [{"name": "file_system", "content": MISSING}]
    for reply in ("There's no xf_missing_probe_file.txt in the workspace.", "Nope, the workspace has no xf_missing_probe_file.txt.", "xf_missing_probe_file.txt isn't there."):
        assert not _terminal_failure(1, True, tools, reply, "is app.py there?"), reply


def test_review_absence_words_about_something_else_do_not_count():
    tools = [{"name": "file_system", "content": "Error: 'app.py' does not exist in the sandbox root. It is EMPTY."}]
    for reply in ("Updated the code; there is no bug left and nothing is missing.",
                  "Fixed the not found error in the handler."):
        assert _terminal_failure(1, True, tools, reply, "edit app.py"), reply
