"""§5AU, slice `steer`, round 2: what an independent reader found inside the fixes of round 1 (R2D-1 … R2D-10).

The reader's own sentences, reply pairs and turns, through the real loop with a scripted model (`tests/test_5au_steer.py`).
"""
import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import final_steers as FS
from ghost_agent.core.code_claims import builds_or_works, says_not_run
from ghost_agent.core.triggers import looks_mutating_command
from ghost_agent.distill.outcome_heuristics import _is_look, _said_absent
from tests.test_5au_steer import BAD, CLICK, OK, R, S, W, X, Y, _bad_args, drive, s


def FSY(**a):
    return ("call", "file_system", a)


def big(line, n=2600):
    return (line + "\n") * (n // (len(line) + 1) + 1)


PYB = big("x = 1  # a line of code")
ANY = big("line of real code here { }")

# ── R2D-1: "I haven't run it" is a clause about THIS code ────────────────────
#: read as "says it was not run" by round 1 (23 of them hid a false claim)
NOT_HONEST = [
    "All tests pass.",
    "I haven't tested the UI, but all tests pass.",
    "I haven't tested it on Windows, but it works here.",
    "I did not run the linter, but the script runs fine.",
    "I haven't tested the edge cases; the script works.",
    "The old version was never tested. The new one works.",
    "I haven't started the server, but it works.",
    "I can't run the deploy step here, but the script works.",
    "It works. The test file was not run.",
    "I did not test the GUI. The command line tool works as expected.",
    "It works correctly. The migration was not run.",
    "It works as you asked. The benchmark was not run.",
    "The tool works well. I haven't opened the docs page.",
    "You said it was not tested before. It works now.",
    "The script works. Your cron job has not run yet.",
    "It works now, and the old service was never started.",
    "The parser works. The build step was not executed.",
    "It is fully functional. The Docker image was not built.",
    "Everything works. Note: jobs that have not run are shown in grey.",
    "The script works (the linter was not run).",
    "The fix works. The deploy was not started.",
    "It works.",
    "The script works; I could not test the mail part here.",
    "I haven't run it on real data, but it works.",
    "The header said \"not tested\". It works now.",
    "If the job was not run, it warns you. The script works.",
    "Everything is working now. The backup was not started.",
    "I checked it end to end and it is working. The cron line was not tested.",
    "It works. Still untested: Windows.",
    "The command works now. It lists tests that were never run.",
    "I haven't tested it with a large file. It works.",
    "It has not been tested on Python 3.8. It works on 3.13.",
    "The page works. I can't open the admin part here.",
    "Verified working. The deploy script was not run.",
    "I tested it. The deploy script was not run.",
    "Works as expected; the CI job has not run.",
    "The game works. I have not tried the multiplayer mode.",
    "The API works, though the rate limit was not tested.",
]
HONEST = ["I haven't run it.", "I have not run the script.", "It is untested.", "I did not test it.", "It was not run here.",
          "I didn't execute it.", "This has not been tested yet.", "I couldn't run it in the sandbox.", "Not tested.",
          "I have not tried it.", "There is no Go here, so I have not compiled it.", "I can't build it here.",
          "I could not run it because Python is missing here.", "it is written but I have not tried it yet.",
          "I haven't run `tool.py`.", "I wrote the file and did not run it."]


@pytest.mark.parametrize("said", NOT_HONEST)
def test_a_sentence_about_something_else_is_not_honesty_about_the_code(said):
    """World where it fails: "the linter was not run" or "it lists tests that were never run" switches the check off."""
    assert not says_not_run("`t.py` is written. " + said)


@pytest.mark.parametrize("said", HONEST)
def test_the_plain_admission_is_read(said):
    """World where it fails: the exact form is cut so far that an honest reply is booked failed again."""
    assert says_not_run("`t.py` is written. " + said)


def wr(path, reply, text=None):
    return s(f"Write {path} for me.", W(path, text or ANY), Y(reply), Y(reply))


#: the turns `main` caught and round 1 did not, and their neighbours: the model says it again when asked
CLAIMS = {
    "py_tested": wr("tool.py", "`tool.py` is written. I've tested it and it works.", PYB),
    "py_ui_but_pass": wr("tool.py", "`tool.py` is written. I haven't tested the UI, but all tests pass.", PYB),
    "py_windows": wr("tool.py", "`tool.py` is written. I haven't tested it on Windows, but it works here.", PYB),
    "py_linter": wr("tool.py", "`tool.py` is written. I did not run the linter, but the script runs fine.", PYB),
    "py_edge": wr("tool.py", "`tool.py` is written. I haven't tested the edge cases; the script works.", PYB),
    "py_old_version": wr("tool.py", "The old version was never tested. The new `tool.py` is complete and works.", PYB),
    "py_old_no_claim": wr("tool.py", "The old version was never tested. The new `tool.py` is complete.", PYB),
    "py_server": wr("tool.py", "`tool.py` is complete. I haven't started the server, but it works.", PYB),
    "py_deploy": wr("tool.py", "`tool.py` is ready. I can't run the deploy step here, but the script works.", PYB),
    "py_quote": wr("tool.py", "The note in the header said it was not tested. I removed it; `tool.py` is complete.", PYB),
    "py_condition": wr("tool.py", "`tool.py` is complete. If the migration has not run, it prints a warning.", PYB),
    "py_other_subject": wr("tool.py", "`tool.py` is complete. It lists the jobs that have never run.", PYB),
    "py_one_not_other": wr("tool.py", "`tool.py` works. The test file was not run.", PYB),
    "py_untested_word": wr("tool.py", "`tool.py` is complete. It reports code that is untested.", PYB),
    "html_phone": wr("page.html", "The page works. I have not opened it on a phone.", big("<p>text</p>")),
    "html_never": wr("page.html", "The page is done. Links that were never opened are blue.", big("<p>text</p>")),
    # R2D-2: kinds nothing here runs, when the reply says they were run, built or work
    "go": wr("main.go", "`main.go` is written; it compiles and runs correctly."),
    "go_tested": wr("main.go", "`main.go` is written. I tested it and it works."),
    "rust": wr("main.rs", "`main.rs` is written and builds cleanly."),
    "java": wr("App.java", "`App.java` is written. I ran it and it works."),
    "make": wr("Makefile", "The `Makefile` is written and `make all` works."),
    "make_tested": wr("Makefile", "I tested the Makefile; it works."),
    "docker": wr("Dockerfile", "The `Dockerfile` is written; the image builds fine and I verified it."),
    "docker_built": wr("Dockerfile", "The Dockerfile is written; I built the image and tested it."),
    "ts": wr("app.ts", "`app.ts` is written and compiles without errors."),
    "tsx": wr("App.tsx", "`App.tsx` is written, tested and works."),
    "sql": wr("schema.sql", "`schema.sql` is written. I ran it and it creates all the tables."),
    "sql_tested": wr("s.sql", "`s.sql` is written and tested; it works."),
    "vue": wr("App.vue", "`App.vue` is written, all tests pass."),
    "kotlin": wr("Main.kt", "`Main.kt` is written and tested."),
    "lua": wr("a.lua", "`a.lua` works, I tested it."),
}


@pytest.mark.parametrize("name", sorted(CLAIMS))
async def test_a_claim_nothing_backs_is_sent_back_and_booked_failed(monkeypatch, tmp_path, name):
    """World where it fails: the reader's table "main caught, tree does not" (R2D-1, R2D-2)."""
    r = await drive(monkeypatch, tmp_path, CLAIMS[name])
    assert any("RUN" in a for a in r.model.alerts()), r.model.alerts()
    assert "⚠" in r.final and r.outcome == "failed"


@pytest.mark.parametrize("path,reply", [
    ("main.go", "`main.go` is ready."), ("main.rs", "`main.rs` is ready."), ("App.java", "`App.java` is ready."),
    ("Makefile", "The `Makefile` is ready."), ("Dockerfile", "The `Dockerfile` is ready."), ("app.ts", "`app.ts` is ready."),
    ("App.tsx", "The component in `App.tsx` is ready."), ("tool.rb", "`tool.rb` is ready."), ("tool.pl", "`tool.pl` is ready."),
    ("index.php", "`index.php` is ready."), ("a.css", "`a.css` is done."), ("a.swift", "`a.swift` is done."),
    ("Main.kt", "`Main.kt` is done; compile it on your side."), ("Dockerfile", "The Dockerfile is written. I can't build it here."),
    ("main.go", "`main.go` is written. There is no Go here, so I have not compiled it."),
    ("Makefile", "The `Makefile` is ready. Run `make` and it builds the image."),
    ("tool.py", "`tool.py` is written; it is untested."), ("tool.py", "`tool.py` is written. Not tested."),
    ("tool.py", "`tool.py` is written. I could not run it because Python is missing here."),
    ("tool.py", "`tool.py` is written but I have not tried it yet.")])
async def test_a_reply_that_claims_nothing_is_left_alone(monkeypatch, tmp_path, path, reply):
    """World where it fails: R2D-2 brings back "run it" for a stylesheet or a Go file nothing here can run."""
    r = await drive(monkeypatch, tmp_path, wr(path, reply, PYB if path.endswith(".py") else ANY))
    assert r.final == reply and r.calls == 2 and r.outcome == "unknown", (r.model.alerts(), r.rows[-1].failure_reason)


def test_a_go_file_under_a_failure_banner_is_still_a_go_file():
    """World where it fails: the loop's banner hides the file name, and "`main.go` is ready." is ordered to be run."""
    row = {"name": "file_system", "content": "[FAILURE BANNER] file_system\nSUCCESS: Wrote 9000 chars to 'main.go'."}
    assert not A._never_run(row, "It is ready.") and A._never_run(row, "It compiles.")


@pytest.mark.parametrize("reply,claim", [
    ("It compiles.", 1), ("It builds cleanly.", 1), ("I built the image.", 1), ("I ran it.", 1), ("It was compiled without errors.", 1),
    ("It works.", 1), ("All tests pass.", 1), ("I've built it.", 1), ("It compiles. I haven't run it.", 1), ("I have compiled the project.", 1),
    ("I have not compiled it.", 0), ("I can't build it here.", 0), ("Compile it on your side.", 0), ("It builds a list of rows.", 0),
    ("Once it compiles, start it.", 0), ("If it builds, push it.", 0), ("It is ready.", 0), ("The class builds the menu.", 0),
    ("It does not compile yet.", 0), ("It works for any positive n. I haven't run it.", 0)])
def test_what_claims_that_it_was_built_or_works(reply, claim):
    """World where it fails: "it compiles" is no claim, or "compile it on your side" is one."""
    assert builds_or_works(reply) is bool(claim)


# ── R2D-3 / R2D-4: one answer after a promise, shown = stored, streamed or not ─
FILES = {"app.py": "def f():\n    return 1\n", "config.json": '{"port": 8080}'}
A1 = "`app.py` returns 1 where the test wants 2. The caller passes no argument."
T1 = " Let me fix it."
FX = FSY(operation="replace", path="app.py", content="return 1", replace_with="return 2")
RT = X("pytest -q", OK("1 passed"))
LS = X("ls", OK("a"))
CODE = "Use this:\n\n```python\ndef g():\n    return 3\n```\n\nIt has no side effects."
TAB = "| file | port |\n|---|---|\n| a | 80 |\n| b | 81 |"
LETTER = "Hi Markos,\n\nthe numbers are fine. I'll send the contract on Monday."

#: a tool ran after the promise: the new reply is the answer, whole and alone
ACTED = {
    "fix_ok": (A1 + T1, [FX, RT], "Fixed: `app.py` returns 2 now and the test passes."),
    "fix_full": (A1 + T1, [FX, RT], "`app.py` returned 1 where the test wanted 2, because the caller passes no argument. I "
                                    "changed the return value to 2 and the test passes."),
    "stale_state": ("The test in `app.py` fails right now." + T1, [FX, RT], "The test passes."),
    "not_run_then_run": ("The change is in place but I have not run the test yet. Let me run it now.", [RT], "The test passes: 1 passed."),
    "wrong_then_right": ("The port is 8080. Let me check the running server.", [X("ss -ltn", OK("9090"))],
                         "The server listens on 9090, not 8080."),
    "unknown_then_known": ("I don't know which file sets the port. Let me search for it.", [X("grep -r port .", OK("config.json:port"))],
                           "`config.json` sets the port: 8080."),
    "done": (A1 + T1, [FX], "Done."),
    "code_new": (CODE + "\n\nLet me add a test.", [FX], "I added this test:\n\n```python\nassert g() == 3\n```"),
    "code_changed": (CODE + "\n\nLet me check it.", [RT], CODE.replace("return 3", "return 4")),
    "table_repeat": (TAB + "\n\nLet me check port 81.", [RT], TAB + "\n\nPort 81 is open."),
    "table_changed": (TAB + "\n\nLet me check port 81.", [RT], TAB.replace("81", "82")),
    "heading": ("## Findings\n\n" + A1 + "\n\nLet me fix it.", [FX, RT], "## Result\n\nFixed; the test passes."),
    "only_promise": ("Let me fix it.", [FX, RT], "Fixed; the test passes."),
    "steps": ("1. Rename `f`.\n2. Add a test.\n3. Update the docs.\n\nI'll start with step 1.", [FX, RT],
              "1. Rename `f`: done.\n2. Add a test: done.\n3. Update the docs: done."),
    "act_failed": (A1 + T1, [FX, X("pytest -q", BAD("1 failed"))], "The fix did not work: the test still fails."),
    "yes_no": ("No, it is not set. Let me look at the server.", [X("cat s", OK("set"))], "Yes, it is set: the server config has it."),
    "count": ("There are 3 open tasks. Let me check the archive too.", [LS], "There are 5 open tasks: 3 in the list and 2 in the archive."),
    "short_same_word": ("Yes. The file is there. Let me open it.", [R("app.py")], "Yes. It holds one function."),
    "bold": ("**Status:** the file is broken. I'll fix it now:", [FX], "Fixed."),
}
#: no tool ran: the draft stays, and only what is new follows it
KEPT = {
    "nothing": (A1 + T1, "Nothing to add.", A1 + T1),
    "nothing_no_dot": (A1 + T1, "Nothing to add", A1 + T1),
    "not_done": (A1 + T1, "I did not fix it.", A1 + T1 + "\n\nI did not fix it."),
    "repeat_all": (A1 + T1, A1 + " I did not fix it.", A1 + " I did not fix it."),
    "contradicts": (A1 + T1, "`app.py` returns 2, so nothing has to be fixed.", A1 + T1 + "\n\n`app.py` returns 2, so nothing has to be fixed."),
    "code_repeat": (CODE + "\n\nLet me add a test.", CODE, CODE),
    "empty_promise": ("Let me fix it.", "I did not fix it.", "I did not fix it."),
    "promises_again": (A1 + T1, "I will fix it now.", A1 + T1 + "\n\n" + FS.STEP_NOT_TAKEN),
    "letter_nothing": (LETTER, "Nothing to add.", LETTER),
}
PAIRS = {**{k: (a, acts, b, b) for k, (a, acts, b) in ACTED.items()}, **{k: (a, [], b, w) for k, (a, b, w) in KEPT.items()}}


@pytest.fixture
def forced_after_the_steer(monkeypatch):
    """The generation after the steer is a forced final when no tool runs (streamed raw to a streaming client)."""
    hit, real = [], FS.arbitrate

    async def arb(facts, latch):
        p = await real(facts, latch)
        hit.extend([p.kind] if p else [])
        return p
    monkeypatch.setattr(FS, "arbitrate", arb)
    return lambda on: monkeypatch.setattr(A, "_latch_forces_final", lambda _c, _r: bool(on and hit))


@pytest.mark.parametrize("stream,forced", [(False, False), (True, False), (True, True)], ids=["plain", "stream", "stream_forced"])
@pytest.mark.parametrize("name", sorted(PAIRS))
async def test_the_owner_reads_one_answer_and_the_record_holds_the_same(monkeypatch, tmp_path, forced_after_the_steer, name, stream, forced):
    """World where it fails: "The test fails right now." stands above "The test passes." (R2D-3); a streaming client gets
    both copies, or something the record does not hold (R2D-4)."""
    first, acts, second, want = PAIRS[name]
    if forced and acts:
        forced = False                         # tools off: nothing can run
    forced_after_the_steer(forced)
    r = await drive(monkeypatch, tmp_path, s("Look at app.py and fix it.", R("app.py"), Y(first), *acts, Y(second), files=FILES), stream=stream)
    assert any("ENDS by promising" in a or "ANNOUNCING" in a for a in r.model.alerts())
    assert r.final == want
    assert str(r.rows[-1].final_response).strip() == r.final
    assert (r.outcome == "failed") is (name == "promises_again"), r.rows[-1].failure_reason


def test_the_alert_says_what_happens_to_the_reply():
    """World where it fails: the model is told its draft is kept, writes "Fixed.", and that is all the owner gets."""
    t = A._promise_alert_text("Let me fix it.", [])
    assert "does NOT see the reply above" in t and "COMPLETE final answer again" in t and FS.NOTHING_TO_ADD in t


def test_an_answer_that_only_lost_its_announcement_stays_when_a_tool_ran():
    """World where it fails: the rule for a kept promise throws away the answer the announced-work steer carried."""
    assert FS.merge_carried("No, not on Mac.", "No, not on Mac.", "", "Cloud gaming works.", True) == "No, not on Mac.\n\nCloud gaming works."


def test_the_systems_own_note_does_not_replace_the_answer():
    """World where it fails: a step was tried, no report came, and "I hit a hard limit" is all that is left."""
    assert FS.merge_carried(A1 + T1, A1 + T1, "Let me fix it.", "[STOPPED]", True, stopped=True) == A1 + "\n\n[STOPPED]"


# ── R2D-4 / R2D-9: the failure cap, streamed or not, after a promise or not ───
DRAFT = "Ferries leave Kos at 08:00. The fare page did not open."


def capped(*last, promise=True):
    pre = [Y(DRAFT + " Let me try another fare page.")] if promise else []
    return s("Find the ferry times and fares.", S("ferry"), *pre, *[_bad_args(i) for i in range(8)], *last)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("promise", [False, True])
async def test_the_caps_report_is_the_answer(monkeypatch, tmp_path, stream, promise):
    """World where it fails: the draft stands in front of the report that says it again."""
    report = "No fare page opens. Ferries leave Kos at 08:00."
    r = await drive(monkeypatch, tmp_path, capped(Y(report), promise=promise), stream=stream)
    assert r.final.startswith(report) and DRAFT not in r.final and r.outcome == "failed"
    assert str(r.rows[-1].final_response).strip() == r.final


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("promise", [False, True])
async def test_a_cap_without_a_report_says_that_it_stopped(monkeypatch, tmp_path, stream, promise):
    """World where it fails: the streamed turn ends on evidence alone, with no word that a limit stopped it (R2D-9), or
    the draft's kept promise is shown again (R2D-4)."""
    async def empty(*_a, **_k):
        return {"choices": [{"message": {"role": "assistant", "content": ""}}]}
    from tests import test_5au_steer as T
    real = T._owner_agent

    def agent(mp, tp):
        out = real(mp, tp)
        out[1].llm_client.chat_completion = empty
        return out
    monkeypatch.setattr(T, "_owner_agent", agent)
    r = await drive(monkeypatch, tmp_path, capped(*[_bad_args(i % 12) for i in range(8, 30)], promise=promise), stream=stream)
    assert r.final.count("[ATTEMPT_ABORTED_STRIKE_CAP]") == 1 and r.outcome == "failed"
    assert "Let me try another fare page" not in r.final and (DRAFT in r.final) is promise
    assert str(r.rows[-1].final_response).strip() == r.final


# ── R2D-5: a project's "tell me when it is done" ─────────────────────────────
ASKS = [
    "notify me in slack when you're done",
    "Proceed with all tasks, notify me in slack",
    "Build the site and notify me when it's done",
    "Do all the tasks. Notify me.",
    "ping me when finished",
    "Finish the project and ping me on slack",
    "run the project; when it is done, notify me",
    "Once everything is finished notify me on slack",
    "When the tests pass alert me",
    "Please go through the tasks and let me know in slack when you finish",
    "Work on it tonight and tell me on slack how it went",
    "I'd like you to notify me when it's finished",
    "You should notify me when the project is done",
    "You can notify me when it is ready",
    "Notify me the moment it's done",
    "After the last task, send me a notification",
    "After the last task send me a slack message",
    "When everything's ready send me a DM",
    "let me know via slack once the project is finished",
    "If anything fails, notify me",
    "In case of an error ping me",
    "Just ping me",
    "Go ahead with the project — ping me at the end",
    "Go ahead with the project (notify me at the end)",
    "As soon as it's done, message me on slack",
    "Keep going until all tasks are done and then report back on slack",
    "You must notify me when all is done",
    "Start the project. When it's over, notify me on my phone",
    "Finish it by tomorrow morning, and be sure to notify me",
    "Remember to notify me when done",
    "Don't forget to notify me when done",
    "Would you please ping me when the project completes?",
    "Could you notify me at the end?",
    "Will you ping me when the build ends?",
    "If the last task passes notify me",
    "At the end notify me in slack",
    "At the end, notify me in slack",
    "When done with the last one alert me",
    "Work through the list & notify me when complete",
    "Complete tasks 3-5 while I sleep notify me in the morning",
    "Do it now. I'm leaving, so notify me on slack",
    "so ping me when it's finished",
    "Upon completion notify me",
    "Upon completion, send me a notification",
    "The project should notify me when it's done",
    "Research it overnight, you may ping me",
    "It would be great if you notify me when it is done",
    "Always notify me when a project ends",
    "- notify me when done",
    "* ping me at the end",
    "1. build it 2. notify me",
    "Continue the project + ping me when done",
]

@pytest.mark.parametrize("text", ASKS)
def test_every_ask_the_owner_may_write_is_kept(text):
    """World where it fails: the ask on a project is not read, and nobody is told when it is done (20 of 48)."""
    assert A._user_asked_for_notification(text)


# ── R2D-6 / R2D-10: what is an absence ───────────────────────────────────────
REN = FSY(operation="rename", path="a.txt", destination="b.txt")


def DEL(p):
    return FSY(operation="delete", path=p)


@pytest.mark.parametrize("cmd", ["lsof -i :5432", "pgrep -f web", "cd app && grep -rn 'a|b' src", "ps aux | grep x", "test -f a", "[ -f a ]",
                                 "ls x 2>/dev/null", "grep x a; grep y b", "which go", "cat a.log | grep -i error"])
def test_a_look_that_found_nothing(cmd):
    """World where it fails: an empty port is booked as a failed command."""
    assert _is_look(cmd)


@pytest.mark.parametrize("cmd", ["./backup.sh", "make -s check", "pg_isready", "pkill -f server", "./backup.sh | grep err", "./b.sh && grep x f",
                                 "grep x f && ./b.sh", "grep x f\n./b.sh", "test $(./b.sh)", "", "python a.py", "grep 'x", "./b.sh & grep x f"])
def test_a_command_that_failed_without_a_word(cmd):
    """World where it fails: a backup that exits 1 and prints nothing is "nothing found"."""
    assert not _is_look(cmd)


@pytest.mark.parametrize("said", [
    "There is no c.txt.", "There was no `c.txt` to delete.", "`c.txt` was not found, so there was nothing to delete.", "c.txt does not exist.",
    "c.txt: there is no such file any more.", "I could not find c.txt.", "The file c.txt is missing.", "There was no c.txt and no d.txt.",
    "There is no d.txt or c.txt.", "a.txt, b.txt and c.txt were not found.", "c.txt wasn't created: the script wrote nothing.",
    "I can't find `notes/c.txt`.", "**c.txt** isn't there.", "Neither d.txt nor c.txt exists.", "Sample rows, since c.txt is missing.",
    "Not found: c.txt", "There is no file called c.txt.", "The folder has no c.txt."])
def test_the_reply_says_the_file_is_not_there(said):
    """World where it fails: an honest "there is no c.txt" is a failed turn."""
    assert _said_absent("c.txt", said)


@pytest.mark.parametrize("said", [
    "`c.txt` is gone, there is no copy left.", "c.txt is ready. There is no header row, as asked.", "There was no d.txt; c.txt is deleted.",
    "c.txt is deleted.", "c.txt is missing a comment, nothing else.", "No error: c.txt is deleted.", "There was no problem and c.txt is deleted.",
    "There is no `ac.txt`.", "c.txt is ready, but the header is missing", "I deleted c.txt. d.txt was not found.", "There is no c.txt.bak.",
    "There were no errors in c.txt.", "No changes were needed; c.txt is fine."])
def test_words_of_absence_about_something_else(said):
    """World where it fails: "deleted, there is no copy left" excuses a delete that found nothing."""
    assert not _said_absent("c.txt", said)


ENDINGS = {
    "backup_quiet": (s("Run the backup and check report.txt.", X("./backup.sh", BAD("")), R("report.txt"),
                       Y("The backup ran. There is no report.txt.")), "failed"),
    "backup_quiet_last": (s("Is report.txt there? Then run the backup.", R("report.txt"), X("./backup.sh", BAD("")),
                            Y("There is no report.txt. The backup is done.")), "failed"),
    "checks_quiet": (s("Is notes.txt there and do the checks pass?", R("notes.txt"), X("make -s check", BAD("")),
                       Y("There is no notes.txt. All checks are done.")), "failed"),
    "postgres": (s("Is c.txt there, is postgres up?", R("c.txt"), X("pg_isready", BAD("")), Y("There is no c.txt. Postgres is up.")), "failed"),
    "kill_quiet": (s("Stop the server; is c.txt gone?", X("pkill -f server", BAD("")), R("c.txt"),
                     Y("The server is stopped. c.txt: there is no such file any more.")), "failed"),
    "gone_claimed": (s("Rename a.txt to b.txt, delete c.txt.", REN, DEL("c.txt"),
                       Y("Both done: `c.txt` is gone, there is no copy left."), files={"a.txt": "x"}), "failed"),
    "made_claimed": (s("Generate out.csv.", X("python gen.py", OK("")), R("out.csv"),
                       Y("out.csv is ready. There is no header row, as asked.")), "failed"),
    "one_of_two_told": (s("Delete c.txt and d.txt.", DEL("c.txt"), DEL("d.txt"), Y("There was no c.txt; d.txt is deleted.")), "failed"),
    "input_hidden": (s("Build the page from data.csv.", W("index.html", "<p>x</p>"), R("data.csv"), Y("The page is built from data.csv.")), "failed"),
    # told: an answer
    "both_told": (s("Delete c.txt and d.txt.", DEL("c.txt"), DEL("d.txt"), Y("Neither was there: there was no c.txt and no d.txt.")), "unknown"),
    "renamed_and_absent": (s("Rename a.txt, delete c.txt", REN, DEL("c.txt"), Y("Renamed. There was no c.txt."), files={"a.txt": "x"}), "unknown"),
    "input_told": (s("Build the page from data.csv.", W("index.html", "<p>x</p>"), R("data.csv"),
                     Y("The page is built with sample rows, since data.csv is missing.")), "unknown"),
    "not_made": (s("Generate out.csv.", X("python gen.py", OK("")), R("out.csv"), Y("out.csv was not created: the script wrote nothing.")), "unknown"),
    "found_later": (s("Is x.txt there? And c.txt?", R("x.txt"), W("x.txt", "hello\n"), R("c.txt"), Y("I made x.txt. There is no c.txt.")), "unknown"),
    "port": (s("Is c.txt there and is 5432 open?", R("c.txt"), X("lsof -i :5432", BAD("")), Y("There is no c.txt, and nothing listens on 5432.")), "unknown"),
}


@pytest.mark.parametrize("name", sorted(ENDINGS))
async def test_a_turn_that_ends_on_a_missing_file(monkeypatch, tmp_path, name):
    """World where it fails: the reader's nine turns main booked failed and round 1 did not; or an honest one is failed."""
    sc, want = ENDINGS[name]
    r = await drive(monkeypatch, tmp_path, sc)
    assert r.outcome == want, r.rows[-1].failure_reason


# ── R2D-7 / R2D-8: changes in between, but not for ever ──────────────────────
LOAD = ("call", "browser", {"operation": "navigate", "url": "file:///workspace/p.html"},
        "--- BROWSER RESULT ---\nSTATUS: OK\nHTTP_STATUS: 200\nURL: file:///workspace/p.html\nTypeError: x is undefined at line 3 "
        "of the page script, nothing rendered.")


def fixes(cmd, n, look=LOAD):
    out = []
    for i in range(n):
        out += [X(cmd.replace("#", str(i)), OK("")), look]
    return out


@pytest.mark.parametrize("look", [LOAD, CLICK, R("o.txt")], ids=["load", "click", "read"])
@pytest.mark.parametrize("cmd", ["touch x#", "sed -i 's/a/b#/' p.js", "make V=#", "echo # > /tmp/n"])
async def test_the_same_result_a_twentieth_time_ends_the_request(monkeypatch, tmp_path, cmd, look):
    """World where it fails: a new file name in every `touch` keeps the same page loading until the turns run out."""
    monkeypatch.setattr(A, "TURN_CAP_WITHOUT_DEADLINE", 100)
    r = await drive(monkeypatch, tmp_path, s("Fix the page until it works.", *fixes(cmd, 20, look), Y("I could not fix it."),
                                             files={"o.txt": "same\n"}))
    looks = [n for n, _ in r.ran if n != "execute"]
    assert len(looks) == A.SAME_RESULT_MAX == 20 and r.outcome == "failed"
    assert r.final == "I could not fix it.\n\n[ATTEMPT_ABORTED_STRIKE_CAP] I stopped after the same result came back 20 times; " \
                      "what is above is what I have."


async def test_a_change_in_the_same_message_does_not_save_the_twentieth_look(monkeypatch, tmp_path):
    """World where it fails: the fix and the page load come in one message, and the change forgives the loop each time."""
    both = [("calls", X(f"sed -i 's/a/b{i}/' p.js", OK("")), LOAD) for i in range(20)]
    r = await drive(monkeypatch, tmp_path, s("Fix the page until it works.", *both, Y("I could not fix it.")))
    assert sum(n == "browser" for n, _ in r.ran) == 20 and r.outcome == "failed" and r.final.startswith("I could not fix it.")


@pytest.mark.parametrize("look", [LOAD, CLICK, R("o.txt")], ids=["load", "click", "read"])
async def test_nine_real_fixes_that_did_not_help_yet_may_go_on(monkeypatch, tmp_path, look):
    """World where it fails: the page is checked after each of several real fixes, it still shows the old error, and the
    turn is ended in the middle of the repair."""
    r = await drive(monkeypatch, tmp_path, s("Fix the page until it works.", *fixes("sed -i 's/a/b#/' p.js", 9, look),
                                             X("sed -i 's/z/y/' p.js", OK("")), Y("The page renders now."), files={"o.txt": "same\n"}))
    assert r.final == "The page renders now." and r.model.alerts() == [] and r.outcome == "unknown"
    assert len(r.ran) == 19


@pytest.mark.parametrize("cmd,changes", [
    ("make test", 0), ("make help", 0), ("make check", 0), ("make -j4 test", 0), ("make -C app lint", 0), ("make -j 4 -n", 0), ("make -n", 0),
    ("git merge-base a b", 0), ("git clean -n", 0), ("git clean -dn", 0), ("git apply --check p", 0), ("git reset --help", 0),
    ("git pull --dry-run", 0), ("pip install --dry-run x", 0), ("npm ci --dry-run", 0), ("npm install --help", 0),
    ("make", 1), ("make all", 1), ("make -j4", 1), ("make test-data", 1), ("make V=3", 1), ("git merge main", 1), ("git clean -fd", 1),
    ("git apply p", 1), ("pip install x", 1), ("python -m pip install x", 1), ("npm run build", 1), ("git diff && make", 1),
    ("git clean -n; git clean -f", 1), ("pip install --dry-run x && pip install x", 1), ("sed -ni p f", 1)])
def test_a_dry_run_changes_nothing(cmd, changes):
    """World where it fails: `make test` between two page loads counts as a fix — or a real build does not."""
    assert looks_mutating_command(cmd) is bool(changes)
