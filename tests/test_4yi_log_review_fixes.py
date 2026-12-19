"""§4YI — the log and reasoning review of 198 benchmark runs (Muse Glimmer 1.5 and Qwen4).

Part 1: answers the agent damaged. Part 2: calls it misread. Part 3: instructions that contradicted each other.
The texts are the recorded shapes with invented names."""
import ast
import asyncio
import json
import re
import shlex

import pytest
from unittest import mock

from ghost_agent.core import code_claims as C
from ghost_agent.core import link_grounding as L
from ghost_agent.core import prompts as P
from ghost_agent.core import quote_bound as Q
from ghost_agent.core import reply_smoothing as R
from ghost_agent.core import strikes as S
from ghost_agent.core import task_state as T
from ghost_agent.sandbox.jobs import PROMOTED_RESULT_BANNER
from ghost_agent.utils import constraints as K

OK0 = "--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\n"
BAD = "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n"
JOB = PROMOTED_RESULT_BANNER + "\n▎ Still running at 91s — promoted to background job job-4ad342c5."


def ex(cmd, out="ok", ok=True, **args):
    return {"name": "execute", "args": {"command": cmd, **args}, "content": (OK0 if ok else BAD) + out}


def wr(path, content="def f():\n    return 1\n"):
    return {"name": "file_system", "args": {"operation": "write", "path": path, "content": content},
            "content": f"SUCCESS: Wrote {len(content)} chars to '{path}'."}


# ── 1a/1c: paragraphs the smoother deleted ───────────────────────────────

def smooth(*paras):
    return R.smooth_reply("\n\n".join(paras)) if hasattr(R, "smooth_reply") else "\n\n".join(paras)


@pytest.mark.parametrize("text,later,beat", [
    ("Good news first: this was not the network, both standbys kept receiving WAL.", [], False),
    ("Good.", [], True), ("Good, that worked.", [], True), ("Great, the build passes now.", [], True),
    ("Okay, let me run the tests again.", [], True),
    ("Great, your flight is confirmed for 09:40.", [], False),
    ("Great, the export of Elena's measurements finished at 09:40.",
     ["The export of Elena's measurements finished at 09:40 without trouble."], True),
    ("Great, the export of Elena's measurements finished at 09:40.",
     ["The export of Elena's measurements finished at 10:15 without trouble."], False),
    ("Okay, no.", [], False), ("Okay: use Redis.", [], False), ("Good, but slow.", [], False),
    ("Okay, restart required.", [], False), ("OK. I need your password.", [], False),
    ("Okay, I will not delete the database.", [], False),
])
def test_an_interjection_is_decoration_and_what_follows_decides(text, later, beat):
    assert R._interjection_is_beat(text, later) is beat


def test_a_heading_is_never_a_superseded_summary():
    a = "## Migration 14 lost 3 rows"
    assert smooth(a, "Restore the table from the March copy.", "Migration 14 lost 3 rows, as said.").startswith(a)
    b = "**Against replacing coal with nuclear**"
    assert b in smooth(b, "It is slow to build.", "The case against replacing coal with nuclear is its slow build.")


KEEP = [  # a reviewer's list: a first version deleted every one of these
    ("I'll delete the old backups, which are the only copy of March.", "Done."),
    ("Restarting the service loses all open sessions.", "Restarted."),
    ("Running the migration drops the old column, so old clients break.", "The migration finished."),
    ("Now running the migration drops the old column.", "The migration finished."),
    ("Checking the log \u2014 the disk filled up overnight.", "I freed some space."),
    ("I should confirm that the backup never ran.", "The job is fixed now."),
    ("Good, the disk is dying. I'll copy the data.", "Copied."),
    ("I have no access to the calendar. I'll check the mail.", "The meeting is Friday."),
    ("The query returned nothing for Elena. I'll list the others.", "Markos, Kostas."),
    ("The capital is Canberra.", "The search confirms it."), ("I'll check, but the capital is Canberra.", "Done."),
    ("I will not delete the database.", "It is untouched."), ("I'll never run this again.", "Done."),
    ("Running it as root is a mistake.", "Use a normal user."), ("I'll delete the March backups now.", "Deleted."),
    # the §4YE drop that failed review twice: an answer written where a note stands
    ("Canberra is the capital of Australia.", "Confirmed."), ("Checking \u2014 it is Sydney, not Canberra.", "Confirmed."),
    ("Checking \u2014 no, the database keeps its log there.", "Yes"), ("Looking now: it is red.", '{"ok": true}'),
    ("I couldn't reach the tracker. I'll read the cached page.", "0"),
    ("I'll read the 14 files.", "Done."), ("I'll check the log.", "Yes, that is right."),
]


@pytest.mark.parametrize("seg,rest", KEEP + [
    ("I'll check staging instead of production.", "The version is 4.2."), ("I'll test with dummy data.", "All 12 checks passed."),
    ("I will do it without a backup.", "The disk is formatted."), ("I'll read the picture to get the number.", "80514"),
])
def test_nothing_beside_a_tool_call_goes_from_above_a_short_answer(seg, rest):
    """A rule that dropped "only announcements" failed review four times (§4YE twice, §4YI twice): there is none."""
    text = seg + "\n\n" + rest
    assert R.drop_pre_tool_segments(text, [seg]) == text


# ── 1d: the hole a removed marker left ───────────────────────────────────

SRC = Q.evidence_text(["The Friendship and Cooperation Treaty between Arvania and Belmora was signed in 1994."])


def test_a_marker_standing_for_the_missing_words_is_shown_not_removed():
    out, _ = Q.apply_quotes('The treaty I did find is the [src: "Friendship and Cooperation Treaty"] — so ask again.', SRC)
    assert "Friendship and Cooperation Treaty" in out and "is the —" not in out and "[src" not in out
    out, _ = Q.apply_quotes('The treaty I did find is the [src: "a phrase nobody wrote"] — so ask again.', SRC)
    assert Q.HOLE_UNVERIFIED.strip() in out
    out, st = Q.apply_quotes('It was signed in 1994 [src: "signed in 1994"].', SRC)
    assert out == "It was signed in 1994." and st["found_quotes"] == ["signed in 1994"]
    for text in ('Choose plan A [src: "signed in 1994"].', 'I know what the risks are [src: "signed in 1994"].',
                 'That is how old it was [src: "signed in 1994"].'):
        out, _ = Q.apply_quotes(text, SRC)
        assert '"' not in out and out.endswith((" A.", " are.", " was."))
    # the sentence goes on with the thing itself: nothing is missing…
    out, _ = Q.apply_quotes('It was signed in 1994 by [src: "Treaty between Arvania"] Arvania.', SRC)
    assert out == "It was signed in 1994 by Arvania."
    # …and with a word that still lacks it, something is
    out, _ = Q.apply_quotes('The one I found is the [src: "Friendship and Cooperation Treaty"] which ended it.', SRC)
    assert "Friendship and Cooperation Treaty" in out
    for text, want in [('We chose the [src: "signed in 1994"] $59 plan.', "We chose the $59 plan."),
                       ('The price is [src: "signed in 1994"] $59.', "The price is $59."),
                       ('Feature X is [src: "never stood anywhere"] not supported on ARM.', "Feature X is not supported on ARM."),
                       ('This is the city she is part of [src: "signed in 1994"].', "This is the city she is part of."),
                       ('It is faster than the others are [src: "signed in 1994"].', "It is faster than the others are.")]:
        assert Q.apply_quotes(text, SRC)[0] == want
    # a path that checks no quotes says nothing about them
    assert Q.strip_leftover_markers('the fee is [src: "fee 12 euros"] €12.') == "the fee is €12."
    # the stream cannot check a quote before it is shown: it never prints one as if it were real
    assert "Lisbon" not in Q.strip_view('The treaty is the [src: "Lisbon Accord of 1987"] \u2014 so it exists.', True)


# ── 1e: the sources line ─────────────────────────────────────────────────

def test_the_sources_line_names_the_page_the_quote_stands_in():
    run = {"name": "deep_research", "content":
           "### SOURCE: https://a.example/one\nThe ferry leaves at noon from pier four.\n"
           "### SOURCE: https://b.example/two\nAn article about something else entirely."}
    reply = "The ferry leaves at noon from pier four, every day of the week in the summer season of 2026. " * 3
    note = L.sources_note(reply, [run], "", ["ferry leaves at noon"])
    assert "a.example" in note and "b.example" not in note
    # a page that was opened is "read", even when the quote stood in its search snippet
    srch = {"name": "web_search", "content": "### 1. Ferry times\nThe last boat is at nine.\n[Source: https://a.example/one]\n"}
    if L.search_result_urls([srch]):
        got = L.sources_note(reply, [run, srch], "", ["last boat is at nine"])
        assert "a.example" in got and L.SOURCES_SNIPPET_HEAD.strip() not in got
    # pages that were read are never replaced by one that was only listed
    got = L.sources_note(reply, [run, {**srch, "content": srch["content"].replace("a.example/one", "c.example/z")}], "", ["last boat is at nine"])
    assert "a.example" in got and "c.example" not in got
    both = L.sources_note(reply, [run], "", [])
    assert "a.example" in both and "b.example" in both


# ── 1b + 2: "never run" ──────────────────────────────────────────────────

MOD = "bench_run/dur-1/durations.py"
LOADS = {
    "sys.path in -c": ex("python3 -c \"\nimport sys; sys.path.insert(0, 'bench_run/dur-1')\nfrom durations import f\nprint(f())\n\""),
    "sys.path.append heredoc": ex("python3 - <<'EOF'\nimport sys\nsys.path.append('bench_run/dur-1')\nimport durations\nEOF"),
    "escaped quotes in the body": ex("python3 -c \"\nimport importlib.util\nspec = importlib.util.spec_from_file_location("
                                     "'d', 'bench_run/dur-1/durations.py')\nprint(f'{\\\"PASS\\\"}')\nprint('done')\n\""),
}


SAID = "I tested it and it works."


def alerted(runs):
    """(alerted at the reply, files the DONE gate holds open)."""
    note = C.unbacked_claim_note(SAID, runs)[0]
    assert bool(C.unbacked_claim_directive(SAID, runs)) is bool(note)
    return bool(note), sorted(sum(C.unbacked_code_writes(runs), []))


@pytest.mark.parametrize("how", sorted(LOADS))
def test_a_module_loaded_this_way_is_not_called_never_run(how):
    assert alerted([wr(MOD), LOADS[how]])[0] is False


@pytest.mark.parametrize("imp", [
    "import importlib.util\nspec = importlib.util.spec_from_file_location('d', 'bench_run/dur-1/durations.py')\nspec.loader.exec_module(spec)\n",
    "from durations import f\n", "try:\n    import durations\nexcept ImportError:\n    raise\n",
    "if __name__ == '__main__':\n    import durations\n", "import importlib\nm = importlib.import_module('durations')\n",
    "import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport durations\n",
    "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).parent))\nimport durations as d\n",
])
def test_a_module_the_run_script_imports_is_not_called_never_run(imp):
    t = "bench_run/dur-1/try_it.py"
    runs = [wr(MOD), wr(t, imp + "print(1)\n"), ex(f"python3 {t}")]
    # …and the DONE gate, which needs certainty, is exactly as strict as before
    assert alerted(runs) == (False, [MOD])


@pytest.mark.parametrize("body", ["print('import durations')\n", "# import durations\n", "import json\n",
                                  "import importlib.util\nspec = importlib.util.spec_from_file_location('d', 'bench_run/dur-1/durations.py')\n"])
def test_a_script_that_does_not_load_it_silences_nothing(body):
    t = "bench_run/dur-1/try_it.py"
    assert alerted([wr(MOD), wr(t, body), ex(f"python3 {t}")]) == (True, [MOD])


def test_a_name_of_the_standard_library_is_the_librarys():
    t = "try_it.py"
    assert alerted([wr("lib/json.py"), wr(t, "import sys\nsys.path.append('lib')\nimport json\n"), ex(f"python3 {t}")])[0]


def test_a_failed_run_of_the_importer_silences_nothing():
    t = "bench_run/dur-1/try_it.py"
    runs = [wr(MOD), wr(t, "import durations\n"), ex(f"python3 {t}", "ValueError: x", ok=False)]
    assert alerted(runs) == (True, sorted([MOD, t]))
    assert "`durations.py` was never run" in C.unbacked_claim_note(SAID, runs)[0]


def test_a_package_member_imported_inline_stays_open_for_the_gate():
    runs = [wr("pkg/core.py"), ex("python3 -c \"\nfrom pkg import core\nprint(core.f())\n\"")]
    assert alerted(runs) == (False, ["pkg/core.py"])


def test_a_later_failed_run_of_the_file_itself_is_said():
    t = "bench_run/dur-1/try_it.py"
    runs = [wr(MOD), wr(t, "import durations\n"), ex(f"python3 {t}"), ex(f"python3 {MOD}", "ValueError: x", ok=False)]
    assert alerted(runs) == (True, [MOD])


def test_a_rewrite_after_the_run_is_untested_again():
    assert alerted([wr(MOD), LOADS["sys.path in -c"], wr(MOD)]) == (True, [MOD])


def test_a_computed_folder_is_no_credit():
    assert alerted([wr(MOD), ex("python3 -c \"\nimport sys; sys.path.insert(0, base + 'x')\nimport durations\n\"")])[0]


NOTE = ("\n[NOTE: the shell's own status was 0 (the LAST command of the list succeeded), but `{}` earlier in it exited 1"
        " — reported as EXIT CODE 1: fix that program, do not re-run the same list.]")


def test_one_failed_program_of_a_list_does_not_fail_the_others():
    good = ("python3 -c \"\nimport importlib.util\nspec = importlib.util.spec_from_file_location('d', '%s')\n"
            "spec.loader.exec_module(spec)\nprint('all passed')\n\"" % MOD)
    first = "python3 - <<'PY'\nfrom bench_run.dur_1.durations import f\nPY"
    res = ex(first + "\n" + good, "all passed" + NOTE.format("python3 - <<'PY' from bench_run.dur_1.durations import f PY"), ok=False)
    assert alerted([wr(MOD), res]) == (False, [MOD])
    # nothing named: the old reading
    assert alerted([wr(MOD), ex(good, "boom", ok=False)]) == (True, [MOD])


A3 = [wr("a.py"), wr("b.py"), wr("c.py")]


@pytest.mark.parametrize("cmd,named,alert", [
    ("python3 a.py\npython3 b.py\necho done", "python3 a.py", "a.py"),
    ("python3 a.py; echo \"rc=$?\"\npython3 b.py\npython3 c.py", "python3 b.py", "a.py"),
    ("python3 a.py && python3 b.py\npython3 c.py\necho done", "python3 c.py", "b.py"),
    ("if python3 a.py; then echo yes; fi\npython3 b.py\necho done", "python3 b.py", "a.py"),
    ("timeout 1 python3 a.py\npython3 b.py\necho done", "python3 b.py", "a.py"),
])
def test_only_a_plain_list_is_told_apart_and_never_for_the_gate(cmd, named, alert):
    """`alert` — a file that failed or never ran, whatever the note could name."""
    files = [w for w in A3 if w["args"]["path"] in cmd]
    runs = files + [ex(cmd, "x" + NOTE.format(named), ok=False)]
    note = C.unbacked_claim_note(SAID, runs)[0]
    assert f"`{alert}`" in note
    assert sorted(sum(C.unbacked_code_writes(runs), [])) == sorted(w["args"]["path"] for w in files)


def test_a_file_both_programs_ran_keeps_the_failure():
    runs = [wr("a.py"), ex("python3 a.py 1\npython3 a.py 2\necho done", "x" + NOTE.format("python3 a.py 1"), ok=False)]
    assert alerted(runs) == (True, ["a.py"])


def test_several_failures_are_said_and_then_nothing_is_forgiven():
    from ghost_agent.tools import execute as E
    cmd = "python3 a.py\npython3 b.py\necho end"
    code, text = E._list_failure(cmd, [(1, [1], "python3 a.py"), (2, [2], "python3 b.py")])
    assert (code, text) == (2, "python3 b.py") and text.others == 1
    note = E._list_failure_note(code, text)
    assert "1 other program(s)" in note and C._named_failure(note) == ""
    assert C._named_failure(E._list_failure_note(1, "python3 a.py")) == C._fingerprint("python3 a.py")


def test_a_run_in_the_background_is_neither_run_nor_never_run():
    runs = [wr("crosscheck.py"), {"name": "execute", "args": {"command": "python3 crosscheck.py"}, "content": JOB}]
    assert C.jobs_running(runs) == {"crosscheck.py": "job-4ad342c5"}
    assert C.unbacked_code_writes(runs)[0] == ["crosscheck.py"]              # the DONE gate still counts it
    d = C.unbacked_claim_directive("I tested it and it works.", runs)
    d = d if isinstance(d, str) else d[0]
    assert "STILL RUNNING" in d and "job-4ad342c5" in d and "Do NOT start it again" in d and "NO RUN" not in d
    note, _ = C.unbacked_claim_note("I tested it and it works.", runs)
    assert "background" in note and "never run" not in note
    said = "I tested the small grids and they pass; the 300-trial run is still going in the background."
    assert not C.unbacked_claim_note(said, runs)[0]
    assert C.unbacked_claim_note("I tested it and it works. The app syncs in the background.", runs)[0]
    stop = {"name": "run", "args": {"action": "stop", "name": "job-4ad342c5"}, "content": "[run job-4ad342c5 stopped]\nstopped"}
    assert C.jobs_running(runs + [stop]) == {}
    # another file with no run at all is still named
    assert C.unbacked_claim_note(said, runs + [wr("other.py")])[0]
    # rewritten after the job started: the job does not run the new text
    assert C.jobs_running(runs + [wr("crosscheck.py")]) == {}


def test_the_alert_admits_what_it_cannot_see():
    d = C.unbacked_claim_directive("I tested it and it works.", [wr("a.py")])
    d = d if isinstance(d, str) else d[0]
    assert "NO RUN of" in d and "name that command" in d


# ── 2: calls the agent misread ───────────────────────────────────────────

@pytest.mark.parametrize("args,op", [
    ({"path": "a.txt", "content": "x"}, "write"), ({"filename": "a.txt", "content": ""}, "write"),
    ({"path": "a.txt", "content": "x", "append": True}, "write"),
    ({"path": "a.txt", "old_string": "x", "new_string": "y"}, "edit"),
    ({"path": "a.txt"}, ""), ({"path": "a.txt", "content": "x", "replace_with": "y"}, ""),
    ({"path": "a.txt", "content": "x", "destination": "b"}, ""), ({"content": "x"}, ""),
    ({"path": "a", "filename": "b", "content": "x"}, ""), ({"path": "a.txt", "content": "x", "operation": "read"}, ""),
    ({"path": "a.txt", "content": "x", "action": "search"}, ""), ({"path": "a.txt", "content": "x", "mode": "append"}, ""),
    ({"path": "a.txt", "content": "x", "overwrite": False}, ""), ({"path": "a.txt", "content": "x", "recursive": True}, ""),
    ({"path": "a.txt", "old_string": "x"}, ""), ({"path": "a.txt", "content": None}, ""), (None, ""),
])
def test_a_missing_operation_is_filled_in_only_when_the_arguments_settle_it(args, op):
    from ghost_agent.core.agent import normalize_fs_append_alias
    from ghost_agent.tools.file_system import infer_fs_operation
    assert infer_fs_operation(args) == op
    if args:
        a = dict(args)
        assert normalize_fs_append_alias(a) is bool(op) and a.get("operation", "") == (op or args.get("operation", ""))


def test_the_tool_itself_never_guesses_and_names_the_likely_operation(tmp_path):
    from ghost_agent.tools.file_system import tool_file_system
    (tmp_path / "n.txt").write_text("12\n")
    r = asyncio.run(tool_file_system(sandbox_dir=tmp_path, path="n.txt", content="needle", action="search"))
    assert (tmp_path / "n.txt").read_text() == "12\n" and r.reason_code == "missing_operation"
    r = asyncio.run(tool_file_system(sandbox_dir=tmp_path, path="n.txt"))
    assert "nothing was done" in str(r) and "operation='read'" in str(r)


@pytest.mark.parametrize("cmd,several", [
    ("python3 -c \"\nfrom a.b import c\n\" 2>&1 || python3 -c \"\nimport json\nprint('x')\n\"\n", True),
    ("python3 -c 'print(1)' && python3 -c 'print(2)'", True), ("python3 -c \"\nprint(1)\n\"; python3 -c \"\nprint(2)\n\"", True),
    ("python3 -c 'print(1)' || python3 -u -c 'print(2)'", True), ("python3 -c 'print(1)' || /usr/bin/python3 -c 'print(2)'", True),
    ("python3 -c \"import subprocess; subprocess.run('python3 -c 1')\"", False),
    ("python3 -c \"print(\"a\")\"", False),
    ("python3 -c 'print(1' || python3 -c 'print(2)'", False),
    ("python3 -c 'print(1)", False),
])
def test_two_inline_programs_are_not_merged_into_one(cmd, several):
    from ghost_agent.tools.execute import _several_inline_programs
    assert _several_inline_programs(cmd) is several


@pytest.mark.parametrize("line,error", [
    ("OK '1hm' raised ValueError", False), ("PASS \"5x\" -> ValueError", False), ("'5x' -> ValueError OK", False), ("['1h'] -> ValueError OK", True),
    ("pass 2 raised MemoryError", True), ("OK 42 raised ValueError", False), ("OK None raised ValueError", False), ("OK 2 raised MemoryError", True), ("OK [3/5] -> TimeoutError", True), ("[worker] -> MemoryError ok", True),
    ("12 passed, 0 failed", False), ("5 passed, 0 errors, 0 failed", False), ("0 failed, 2 errors", True),
    ("ValueError: token is not ok", True), ("AssertionError: expected OK", True), ("Error: not OK", True),
    ("OK, connection failed", True), ("OK 3 Failed 2", True), ("failed=0 errors=1", True),
    ("error: 0 rows found, expected 5", True), ("OK but got ValueError", True), ("raised ValueError instead of OK", True),
    ("PASS 2 crashed: KeyError", True), ("OK -> server died with ConnectionError", True), ("pass 2/3 aborted by MemoryError", True),
    ("FAIL: no exception raised", True), ("errors found: 5, 0 failed", True), ("0 failed, two errors found", True),
    ("The server cannot; giving up", True), ("OK 'db' -> ValueError, retrying", True),
    ("cannot build grid without 'type'", True), ("ERR spec: ValueError: bad", True), ("3 passed, 1 failed", True),
    ("OK so far, then FAILED at row 3", True), ("Traceback (most recent call last):", True), ("error: 10", True),
    ("2 passed, 0 failed, then a ValueError", True),
])
def test_under_exit_0_good_news_is_not_an_error(line, error):
    assert bool(S.error_line(OK0 + line, tool="execute")) is error
    if line:
        bad = S.error_line(BAD + line, tool="execute")               # a failed run is read as before
        assert bad and (not S._ERROR_LINE_RE.search(line) or bad == line)


def facts(*runs):
    return T.task_state_facts(list(runs))


def test_a_failure_is_over_when_the_same_call_passed():
    bad = ex("python3 t.py", "ValueError: x", ok=False)
    assert facts(bad)["last_failure"] and not facts(bad, ex("python3 t.py"))["last_failure"]
    assert facts(bad, ex("python3 t.py"))["failures"] == 1
    for other in ("cat t.py", "python3 t.py --dev", "python3 -m py_compile t.py"):
        assert facts(bad, ex(other, "fine"))["last_failure"], other
    miss = {"name": "file_system", "args": {"operation": "edit", "path": "a.py"}, "content": "Error: text not found"}
    read = {"name": "file_system", "args": {"operation": "read", "path": "a.py"}, "content": "x = 1"}
    assert facts(miss, read)["last_failure"] and not facts(miss, wr("a.py"))["last_failure"]
    assert facts(miss, wr("b.py"))["last_failure"]
    # a reviewer's list: a part of what failed passed, the rest is still broken
    push = ex("python3 gen.py && git push origin main", "Error: authentication failed", ok=False)
    assert facts(push, ex("python3 gen.py"))["last_failure"]


def test_a_running_job_is_listed_and_is_no_failure():
    job = {"name": "execute", "args": {"command": "python3 long.py"}, "content": JOB + "\n  0 failed, error rate 3"}
    f = facts(job)
    assert f["failures"] == 0 and f["jobs"] == [{"id": "job-4ad342c5", "command": "python3 long.py"}]
    text = T.render_task_state([job])
    assert "Still running in the background" in text and "name='job-4ad342c5'" in text and "python3 long.py" in text
    for act in ("collect", "stop"):
        done = {"name": "run", "args": {"action": act, "name": "job-4ad342c5"}, "arguments": {"action": act, "name": "job-4ad342c5"},
                "content": "[run job-4ad342c5 exited 0]\nEXIT CODE: 0\nok"}
        assert facts(job, done)["jobs"] == [], act
    # a transcript that only quotes the sentence is no job
    assert facts(ex("cat notes", "promoted to background job job-4ad342c5"))["jobs"] == []


PAGE = "app/index.html"


def test_a_page_only_a_script_touched_is_listed_and_the_line_says_why():
    """Reading a script for clicks was wrong four ways in review (a commented click, `a.fill(0)`, another site's page,
    a caught timeout): the page stays listed, and the line tells the model what it cannot see."""
    page = wr("app/index.html", "<script>1</script>")
    runs = [page, wr("app/try_page.py", "# page.click('a')\nprint(open('index.html').read())"), ex("python3 app/try_page.py")]
    assert T.untested_pages(runs) == ["app/index.html"]
    out = T.render_task_state(runs)
    assert "A script of your own that clicked it is not seen here" in out and "file:///workspace/app/index.html" in out


def test_the_hints_after_a_failure_fit_the_failure():
    from ghost_agent.tools.fallback_chains import get_fallback_chain_hint as chain
    from ghost_agent.tools.tool_failure import get_fallback_hint
    assert chain("execute", "AssertionError: 4 != 3") is None
    for e in ("SyntaxError: invalid syntax", "IndentationError: x", "unexpected EOF while parsing"):
        assert chain("execute", e)
    h = get_fallback_hint("execute", "ModuleNotFoundError: No module named 'durations'")
    assert "file of yours" in h and "hyphen" in h and "pip install" in h


# ── 3: one rule where two stood ──────────────────────────────────────────

def test_the_marker_rule_asks_for_no_counting_and_for_whole_sentences():
    assert "3 to 15" not in Q.RULE and "no need to count" in Q.RULE and "complete, full stop included" in Q.RULE
    assert "your own commands printed" in Q.RULE and "form the user fixed" in Q.RULE


def test_search_or_answer_is_one_test():
    s = P.SYSTEM_PROMPT
    # measured 12-19: "search only what can change" stopped Qwen4 searching (6 of 6 → 1 of 6 on a false premise)
    assert "not common sense, even when you think you know it: WEB FACTS" in s and "ALWAYS use `web_search` FIRST" in s
    assert "you MUST begin your reply with a short" not in s


def test_the_shell_pin_agrees_with_the_execute_description():
    from ghost_agent.core.agent import _render_cwd_pin
    from ghost_agent.tools.registry import TOOL_DEFINITIONS
    desc = next(t["function"]["description"] for t in TOOL_DEFINITIONS if t["function"]["name"] == "execute")
    pin = _render_cwd_pin(None)
    assert "cd <folder> &&" in desc and "cd <folder> &&" in pin and "ANYWHERE" not in pin
    assert "/tmp exists" in desc and "/tmp" not in pin
    for text in (desc, P.QWEN_TOOL_PROMPT, P.SYSTEM_PROMPT):
        assert "never arithmetic in your head" not in text and "step or two" in text


LOG = ("Which replica lagged?\n2026-03-02 01:40:00 UTC LOG: checkpoint starting: time\n"
       "2026-03-02 01:47:13 UTC HINT: Consider increasing max_wal_size\n"
       "  Filter: ((id = 4) AND (status = 'open'::text))\n")


@pytest.mark.parametrize("text,want", [
    (LOG, []),
    (LOG + "Do not guess.", ["Do not guess"]),
    ("DELETE nothing", ["DELETE nothing"]), ("Run it ON the server", ["Run it ON the server"]),
    ("DROP nothing from the table", ["DROP nothing from the table"]), ("WARN before deleting anything", ["WARN before deleting anything"]),
    ("Filter: never show deleted rows", ["Filter: never show deleted rows"]), ("HINT: do not touch prod", ["HINT: do not touch prod"]),
    ("2026-12-19 10:00 - never restart the primary before noon", ["2026-12-19 10:00 - never restart the primary before noon"]),
    ("[2026-12-19 10:00] Elena: do not change the schema", ["[2026-12-19 10:00] Elena: do not change the schema"]),
    ("Put the answer in a ```json block.\nNever include comments.", ["Never include comments"]),
    ("Do not use the expensive plan (cost is critical).", ["Do not use the expensive plan (cost is critical)"]),
    ("Do not run this query on prod (cost=high)", ["Do not run this query on prod (cost=high)"]),
    ('File "config.py", line 12 must not be changed', ["line 12 must not be changed"]),
    ("2026-12-20 09:00 WARNING: do not call Maria", ["2026-12-20 09:00 WARNING: do not call Maria"]),
    ("All timestamps in UTC please", ["All timestamps in UTC please"]),
    ("Return ONLY a JSON object, do not touch main.py, never use regex",
     ["Return ONLY a JSON object", "do not touch main.py", "never use regex"]),
    ("Begin your reply with BLUF, then give ONLY the facts", ["Begin your reply with BLUF", "then give ONLY the facts"]),
    ("Return ONLY a JSON object with keys \"a\", \"b\" and \"c\".", ["Return ONLY a JSON object with keys \"a\", \"b\" and \"c\""]),
    ("Use `rm`, but NEVER delete logs", ["but NEVER delete logs"]),
    ("do NOT DROP the table", ["do NOT DROP the table"]),
])
def test_pasted_program_text_is_no_rule_of_the_user(text, want):
    assert K.extract_constraints(text) == want


@pytest.mark.parametrize("text,brief", [
    ("make the chart for Elena bigger", True),
    ("Which replica lagged? Use the logs below.", False),
    ("explain the plan below", False), ("write it in 300 words", False), ("give me a 60-line poem", False),
    ("add a 3 line header comment", False), ("move the file to notes", True),
])
def test_brevity_is_not_asked_of_a_message_that_wants_words(text, brief):
    from ghost_agent.selfhood import intent as I
    assert I._asks_for_words(text) is not brief
    with mock.patch.object(I, "_past_doubt", lambda *a: True), mock.patch.object(I, "_felt", lambda *a: False):
        assert (I._clause("instruction", {}, text, False, "owner", None) == I.REG_BRIEF) is brief


def test_whole_words_open_the_long_thinking_budget():
    from ghost_agent.core import agent as A
    call = A.classify_thinking_budget
    assert call("a character tuned to fortune and terror") == "tight"
    assert call("debugging an algorithm: why two errors?") == "extended"
    assert call("my PostgreSQL vacuum is slow") == "extended"
    assert call("why is there a TimeoutError") == call("ClientError traceback") == "extended"
    assert A.classify_thinking_budget("fix this ValueError", has_coding_intent=True) == "extended"


def _agent_calls(wanted):
    """[(line, call)] of agent.py whose callee reads ``wanted`` ("messages.extend")."""
    import ghost_agent
    from pathlib import Path
    tree = ast.parse((Path(ghost_agent.__file__).parent / "core/agent.py").read_text())
    return sorted(((n.lineno, n) for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == wanted),
                  key=lambda x: x[0])


def test_the_constraint_alert_follows_the_result_it_is_about():
    flush = [ln for ln, c in _agent_calls("messages.extend") if ast.unparse(c.args[0]) == "_alerts_after_result"]
    held = [ln for ln, _ in _agent_calls("_alerts_after_result.append")]
    results = [ln for ln, c in _agent_calls("messages.append") if "tool_msg" in {n.id for n in ast.walk(c) if isinstance(n, ast.Name)}]
    assert len(flush) == 1 and held and max(held) < flush[0]
    assert any(max(held) < ln < flush[0] for ln in results)           # the tool result goes in between


def test_a_leaked_think_tag_is_cut_from_a_caption(tmp_path):
    from ghost_agent.tools import vision as V
    from PIL import Image
    Image.new("RGB", (64, 64), "white").save(tmp_path / "a.png")

    class Client:
        vision_clients = [{"url": "x"}]

        async def chat_completion(self, *a, **k):
            return {"choices": [{"message": {"content": "the digits look like 8\n</think>\n80514"}, "finish_reason": "stop"}]}

    out = str(asyncio.run(V.tool_vision_analysis(action="describe", target="a.png", llm_client=Client(), sandbox_dir=tmp_path)))
    assert V.re.split(r"(?<![`'\"\w])</think>(?![`'\"])", "code: `if '</think>' in s:` and a red line")[0].startswith("code")
    assert "80514" in out and "</think>" not in out and "digits look like" not in out


def test_two_inline_programs_reach_the_shell_as_sent(tmp_path):
    from ghost_agent.tools.execute import tool_execute
    sent = []

    class Box:
        def execute(self, cmd, **k):
            sent.append(str(cmd))
            return "ok", 0

        def to_thread(self, *a, **k):
            raise AssertionError

    long = "import json; a = [1, 2, 3]; b = {'k': a}; print(json.dumps(b)); print(len(a)); print('%s')"
    cmd = 'python3 -c "' + long % "first" + '" 2>&1 || python3 -c "' + long % "second" + '"'
    asyncio.run(tool_execute(command=cmd, sandbox_dir=tmp_path, sandbox_manager=Box()))
    assert any("first" in c and "second" in c and "||" in c for c in sent), sent


def test_the_rejected_draft_is_carried_with_its_note():
    from ghost_agent.core.agent import _po_note_carry, _with_carry, draft_with_note
    d = draft_with_note(SAID)
    # the repair round may have run the file since: the note claims nothing about what was or was not run
    assert d.startswith(SAID) and "not confirmed" in d and "never" not in d.lower()
    ctx = type("Ctx", (), {})()
    _po_note_carry(ctx, "r1", 0, d)
    assert _with_carry(ctx, "r1", "CRITICAL: down").startswith(SAID)
    wired = [c for _, c in _agent_calls("_po_note_carry") if any(
        isinstance(x, ast.Call) and ast.unparse(x.func) == "draft_with_note" for x in c.args)]
    assert len(wired) == 1


# ── review 2, the tool half ──────────────────────────────────────────────

@pytest.mark.parametrize("args,refused", [
    ({"path": "a.js", "content": "const y"}, True), ({"path": "a.js", "operation": "write", "content": "x"}, True),
    ({"path": "a.js", "operation": "read"}, False), ({"path": "a.js"}, False),
])
def test_a_cut_off_call_without_its_operation_never_becomes_a_write(args, refused):
    from ghost_agent.core.agent import _cut_call_must_not_run
    assert _cut_call_must_not_run({"function": {"name": "file_system", "arguments": dict(args)}}) is refused


def job(cmd):
    return {"name": "execute", "args": {"command": cmd}, "content": JOB}


def test_a_build_still_running_in_a_job_built_nothing_yet():
    runs = [wr("main.c", "int main(){}"), job("gcc -o app main.c"), ex("./app")]
    assert sorted(sum(C.unbacked_code_writes(runs), [])) == ["main.c"]
    runs = [wr("main.c", "int main(){}"), ex("gcc -o app main.c"), ex("./app")]
    assert C.unbacked_code_writes(runs) == ([], [])


@pytest.mark.parametrize("reply,told", [
    ("I ran it as job-4ad342c5 and all tests pass; it works.", False),
    ("I tested the app and it works. It includes a background job that syncs mail.", False),
    ("I tested it and it works, and it is still running on port 8000.", False),
    ("I tested the parser and it works. The 300-trial run is still going in the background as job-4ad342c5.", True),
])
def test_only_saying_that_the_run_is_not_over_discloses_it(reply, told):
    runs = [wr("d/mod.py"), job("python3 d/mod.py")]
    assert bool(C.unbacked_claim_note(reply, runs)[0]) is not told


def test_a_job_that_ended_is_not_running():
    runs = [wr("d/mod.py"), job("python3 d/mod.py")]
    assert C.jobs_running(runs) and T.running_jobs(runs)
    for text in ("[run job-4ad342c5 exited \u2014 the exit code was not recorded: judge it by the output]\nEXIT CODE: none",
                 "job-4ad342c5 (job) exited, 12 s"):
        over = runs + [{"name": "run", "args": {"action": "status", "name": "job-4ad342c5"}, "content": text}]
        assert C.jobs_running(over) == {} and T.running_jobs(over) == []
    still = runs + [{"name": "run", "args": {"action": "status", "name": "job-4ad342c5"}, "content": "job-4ad342c5 running, 12 s"}]
    failed_stop = runs + [{"name": "run", "args": {"action": "stop", "name": "job-4ad342c5"},
                           "content": "RUN ERROR: 'job-4ad342c5' is still running after the stop."}]
    for rows in (still, failed_stop):
        assert C.jobs_running(rows) and T.running_jobs(rows)


def test_a_guess_is_withdrawn_by_a_failure_a_caught_error_and_a_shared_name():
    t = "t.py"
    load = wr(t, "import sys\nsys.path[:0] = ['x', 'y']\nsys.path.append('x')\nsys.path.append('y')\nimport mod\n")
    good, bad = ex(f"python3 {t}"), ex(f"python3 {t}", "ValueError: x", ok=False)
    one = [wr("x/mod.py"), load]
    assert not alerted(one + [good])[0]
    assert "`mod.py`" in C.unbacked_claim_note(SAID, one + [good, bad])[0]
    assert alerted(one + [ex(f"python3 {t}", "skipped: ModuleNotFoundError: No module named 'mod'")])[0]
    assert alerted([wr("x/mod.py"), wr("y/mod.py"), load, good])[0]


def test_another_click_on_the_page_is_not_the_one_that_failed():
    def act(a, sel, out):
        return {"name": "browser", "args": {"action": a, "url": "http://x/", "selector": sel}, "content": out}
    miss = act("interact", "#save", "Error: no such button")
    assert facts(miss)["last_failure"]
    assert facts(miss, act("screenshot", "", "saved"))["last_failure"] and facts(miss, act("interact", "#other", "clicked"))["last_failure"]
    assert not facts(miss, act("interact", "#save", "clicked"))["last_failure"]


def test_a_failed_collect_and_a_failed_list_member_withdraw_the_guess():
    t = "t.py"
    runs = [wr("x/mod.py"), wr(t, "import sys\nsys.path.append('x')\nimport mod\n"), ex(f"python3 {t}")]
    assert "mod.py" not in C.unbacked_claim_note(SAID, runs)[0]
    late = runs + [job(f"python3 {t}"), {"name": "run", "args": {"action": "collect", "name": "job-4ad342c5"},
                                         "content": "[run job-4ad342c5 exited exit=1]\nEXIT CODE: 1\nValueError: x"}]
    assert "`mod.py`" in C.unbacked_claim_note(SAID, late)[0]


@pytest.mark.parametrize("said", ["The test has not reported any errors.", "The old script is still working.",
                                  "The job has not ended with any error."])
def test_these_disclose_nothing(said):
    runs = [wr("a.py"), job("python3 a.py")]
    assert C.unbacked_claim_note("I tested it and it works. " + said, runs)[0]


def test_the_collect_hint_does_not_end_a_running_job():
    runs = [wr("a.py"), job("python3 a.py"), {"name": "run", "args": {"action": "collect", "name": "job-4ad342c5"},
            "content": "[run job-4ad342c5 \u2014 running] no result yet; collect it when it has ended"}]
    assert C.jobs_running(runs) and T.running_jobs(runs)


@pytest.mark.parametrize("cmd", ["python3 a.py\ntrue || python3 b.py\necho x", "python3 a.py\ntest -f x || python3 b.py\necho x", "python3 a.py\nexit 0\npython3 b.py",
                                 "python3 a.py\nf() { python3 b.py; }\necho x"])
def test_a_program_the_list_never_reached_is_still_named(cmd):
    runs = [wr("a.py"), wr("b.py"), ex(cmd, "x" + NOTE.format("python3 a.py"), ok=False)]
    assert "`b.py`" in C.unbacked_claim_note(SAID, runs)[0]


def test_the_drafts_note_stands_outside_an_open_code_block():
    from ghost_agent.core.agent import draft_with_note
    assert draft_with_note("See:\n```py\nx = 1").count("```") == 2


@pytest.mark.parametrize("text", ["An ambulance was called {}.", "Yes, we are {}.", "I would take option a {}.",
                                  "The victims have not been named {}.", "I know what the town is called {}."])
def test_a_complete_sentence_stays_as_it_is(text):
    for q in ("signed in 1994", "never stood anywhere"):
        assert Q.apply_quotes(text.format('[src: "%s"]' % q), SRC)[0] == text.replace(" {}", "")


def test_a_long_inline_body_is_read_once():
    import time
    cmd = 'python3 -c "\n' + 'print(f\'{\\"a\\"}\')\n' * 12000 + '"'
    t0 = time.time()
    assert len(C._command_lines(cmd)) == 1
    assert time.time() - t0 < 2
