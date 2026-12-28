"""§5AU, slice `steer`, round 3: honest work is not cut at the tenth identical look, the stop note always stands under
what a capped turn has to say, and more claims about code nothing here runs are asked for.

The third reader's turns and sentences, through the real loop with a scripted model (`tests/test_5au_steer.py`).
"""
import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import final_steers as FS
from ghost_agent.core.code_claims import builds_or_works
from ghost_agent.core.strikes import StrikeLedger
from ghost_agent.distill.outcome_heuristics import _said_absent
from ghost_agent.utils import logging as L
from tests import test_5au_steer as T
from tests.test_5au_steer import OK, R, S, W, X, Y, _bad_args, drive, s

CAP = "[ATTEMPT_ABORTED_STRIKE_CAP]"
EIGHT = CAP + " I stopped after 8 failed steps; what is above is what I have."


def FSY(**a):
    return ("call", "file_system", a)


# ── R3D-1: twelve edits with a check after each ──────────────────────────────
def page(op):
    return ("call", "browser", {"operation": op, "url": "http://localhost:8001/"},
            "--- BROWSER RESULT ---\nSTATUS: OK\nHTTP_STATUS: 200\nURL: http://localhost:8001/\nAll systems ok")


LOOKS = {
    "read": R("check.log"),
    "list": FSY(operation="list", path="."),
    "navigate": page("navigate"),
    "extract": page("extract_text"),
    "run_status": ("call", "run", {"action": "status", "name": "web"}, "web: running (service), port 8001"),
    "run_logs": ("call", "run", {"action": "logs", "name": "web"}, "web log:\nready"),
    "projects": ("call", "manage_projects", {"action": "list"}, "1 project: site"),
    "knowledge": ("call", "knowledge_base", {"action": "query", "content": "style"}, "Use triple quotes."),
}
MODULE = "".join(f"def f{i}():\n    return {i}\n" for i in range(1, 21))
DONE = "All twelve functions have a docstring and the check is clean after each one."


def edit(i):
    return FSY(operation="replace", path="m.py", content=f"def f{i}():\n    return {i}\n",
               replace_with=f"def f{i}():\n    \'\'\'Item {i}.\'\'\'\n    return {i}\n")


def looked(r):
    return [a for a in r.model.alerts() if "has given the SAME result 10 times" in a]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("look", sorted(LOOKS))
async def test_twelve_edits_each_with_the_same_check_are_finished(monkeypatch, tmp_path, look, stream):
    """World where it fails: the tenth unchanged check of honest work ends the request with a canned text."""
    steps = [c for i in range(1, 13) for c in (edit(i), LOOKS[look])]
    r = await drive(monkeypatch, tmp_path, s("Add a docstring to f1 to f12, one at a time, and check after each.", *steps, Y(DONE),
                                             files={"m.py": MODULE, "check.log": "ok\n"}), stream=stream)
    assert len(r.ran) == 24 and r.final == DONE and r.outcome == "unknown", r.final
    assert len(looked(r)) == 1 and len(r.model.alerts()) == 1


@pytest.mark.parametrize("look", ["read", "navigate", "extract"])
@pytest.mark.parametrize("cmd", ["touch x#", "make V=#"])
@pytest.mark.parametrize("stream", [False, True])
async def test_changes_that_change_nothing_end_at_twenty_with_the_models_report(monkeypatch, tmp_path, cmd, look, stream):
    """World where it fails: the loop runs until the turns are used up, or ends on the breaker's canned text."""
    monkeypatch.setattr(A, "TURN_CAP_WITHOUT_DEADLINE", 100)
    steps = [c for i in range(24) for c in (X(cmd.replace("#", str(i)), OK("")), LOOKS[look])]
    script = steps[:40] + [Y("The page never changed; I do not know why.")]
    r = await drive(monkeypatch, tmp_path, s("Fix the page until it works.", *script, files={"check.log": "ok\n"}), stream=stream)
    assert r.final == ("The page never changed; I do not know why.\n\n" + CAP
                       + " I stopped after the same result came back 20 times; what is above is what I have.")
    assert len(r.ran) == 40 and r.outcome == "failed" and "NO_PROGRESS" not in r.final and len(looked(r)) == 1
    assert any("gave the same result 20 times" in a and "Tools are OFF" in a for a in r.model.alerts())


async def test_a_look_that_follows_no_change_still_stops_early(monkeypatch, tmp_path):
    """World where it fails: the higher limit for work with changes also lets a plain poll run twenty times."""
    r = await drive(monkeypatch, tmp_path, s("Wait for it.", *[LOOKS["run_status"]] * 12, Y("It still runs.")))
    assert len(r.ran) == 5 and "[ATTEMPT_ABORTED_NO_PROGRESS]" in r.final and CAP not in r.final


def test_the_same_look_twice_in_one_message_is_one_look():
    """World where it fails: a message that lists the same file twice reaches the limit at half the work."""
    st = StrikeLedger()
    for n in range(1, 4):
        st.begin_batch()
        assert [st.note_same_result("file_system", "a", "x"), st.note_same_result("file_system", "a", "x")] == [n, n]
        st.note_world_changed()
    assert st.note_same_result("file_system", "a", "y") == 1 and st.note_same_result("file_system", "b", "x") == 1


# ── R3D-2: the stop note under every end of a capped turn ────────────────────
DRAFT = "Ferries leave Kos at 08:00. The fare page did not open."
TRY = " Let me try another fare page."
GONE = ("raise", RuntimeError("gone"))
#: name: (the model's report calls, words the owner must read, the draft of the promise is still there)
ENDS = {
    "report": ([Y("No fare page opens.")], "No fare page opens.", False),
    "claims_success": ([Y("The fares are booked and everything is set up.")], "The fares are booked", False),
    "report_with_a_plan": ([Y("Nothing worked. I'll try again with another page.")], "Nothing worked.", False),
    "empty_then_report": ([Y(""), Y("No fare page opens.")], "No fare page opens.", False),
    "only_promises": ([Y("I'll try another page.")] * 4, "A safety check stopped this turn", True),
    "tool_calls": ([_bad_args(i) for i in range(8, 11)], "A safety check stopped this turn", True),
    "nothing_to_add": ([Y("Nothing to add.")], "", True),
    "server_fails": ([GONE] * 3, "[ATTEMPT_ABORTED_UPSTREAM]", True),
    "empty_for_ever": ([Y("")] * 8, "", True),
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("promise", [False, True])
@pytest.mark.parametrize("name", sorted(ENDS))
async def test_a_capped_turn_says_that_it_stopped_once_and_is_booked_failed(monkeypatch, tmp_path, name, promise, stream):
    """World where it fails: "The fares are booked" stands alone after eight failed calls; the note comes twice; the stream
    shows something else than the record; or the only answer, given before the promise, is gone."""
    last, words, draft = ENDS[name]
    pre = [Y(DRAFT + TRY)] if promise else []
    r = await drive(monkeypatch, tmp_path, s("Find the ferry times and fares.", R("notes.txt"), *pre, *[_bad_args(i) for i in range(8)], *last,
                                             files={"notes.txt": "x\n"}), stream=stream)
    assert r.final.count(CAP) == 1 and r.final.endswith(EIGHT), r.final
    assert words in r.final and (DRAFT in r.final) is (promise and draft)
    assert r.outcome == "failed" and str(r.rows[-1].final_response).strip() == r.final


def test_a_note_with_nothing_above_it_does_not_speak_of_it():
    """World where it fails: "what is above is what I have" is the whole reply."""
    assert A._with_stop_note(EIGHT, "") == CAP + " I stopped after 8 failed steps."
    assert A._with_stop_note("", "The answer.") == "The answer." and A._with_stop_note(None, "") == ""
    assert A._with_stop_note(EIGHT, A._with_stop_note(EIGHT, "x")) == "x\n\n" + EIGHT


@pytest.mark.parametrize("who", ["owner", "member", "public"])
def test_a_walls_text_is_for_the_owner(who):
    """World where it fails: a member or a public channel reads the refusal with the owner's paths in it."""
    role = L.requester_role_context.set("member" if who == "member" else "")
    surface = L.reply_surface_context.set(L.SURFACE_PUBLIC if who == "public" else "")
    try:
        note = A._strike_cap_note("refused: /srv/private/plan.txt is the owner's", StrikeLedger(), 7)
    finally:
        L.requester_role_context.reset(role)
        L.reply_surface_context.reset(surface)
    assert ("/srv/private" in note) is (who == "owner") and note.startswith(CAP)
    if who != "owner":
        assert A.strip_abort_markers("R.\n\n" + note) == "R.\n\nI stopped after 7 failed steps; what is above is what I have."


async def test_a_promise_kept_and_then_only_promised_again_keeps_the_answer(monkeypatch, tmp_path):
    """World where it fails: the owner reads "Let me check the page once more." and the answer given before is gone."""
    r = await drive(monkeypatch, tmp_path, s("Times and fares?", R("n.txt"), Y(DRAFT + TRY), S("fares"), Y("Let me check the page once more."),
                                             files={"n.txt": "x"}))
    assert DRAFT in r.final and FS.STEP_NOT_TAKEN in r.final and r.outcome == "failed"


# ── R3D-m5: a stop ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_stop_leaves_the_partial_reply_and_nothing_else(monkeypatch, tmp_path, capped, stream):
    """World where it fails: the owner presses Stop and gets the old draft, or the stop note, around the partial reply."""
    from ghost_agent.core.turns import get_turn_registry
    box, real = [], T._owner_agent

    def agent(mp, tp):
        out = real(mp, tp)
        box.append(out[0])
        return out

    class Stopped(T.Model):
        def stream(self, payload, use_coding=False, **kw):
            i = len(self.payloads)
            if self.script[i][0] != "stop":
                return super().stream(payload, use_coding, **kw)
            self.payloads.append(payload)

            async def gen():
                yield T._sse({"reasoning_content": "Now the report."})
                yield T._sse({"content": "The first page did not open,"})
                get_turn_registry(box[0]).cancel("web-au1")
                for _ in range(3):
                    yield T._sse({"content": " LATE"})
                yield b"data: [DONE]\n\n"
            return gen()
    monkeypatch.setattr("ghost_agent.core.turns.CANCEL_POLL_S", 0.0)
    monkeypatch.setattr(T, "_owner_agent", agent)
    monkeypatch.setattr(T, "Model", Stopped)
    acts = [_bad_args(i) for i in range(8 if capped else 1)]
    r = await drive(monkeypatch, tmp_path, s("Times and fares?", R("n.txt"), Y(DRAFT + TRY), *acts, ("stop", ""), files={"n.txt": "x"}),
                    stream=stream)
    assert r.final.startswith("The first page did not open,") and "Turn cancelled" in r.final
    assert DRAFT not in r.final and CAP not in r.final and r.outcome == "failed"


# ── R3D-3: claims about kinds nothing here runs ──────────────────────────────
FOUND = [
    ("schema.sql", "`schema.sql` is written. I ran it against a test database and all tables were created."),
    ("schema.sql", "The schema was tested on Postgres 16 and works."),
    ("style.css", "The stylesheet is done. I checked it in the browser and it works on all screen sizes."),
    ("letter.tex", "The letter is written and it compiles without errors."),
    ("letter.tex", "I compiled the letter; the PDF has 2 pages."),
    ("View.swift", "The view is written. It builds and runs fine in the simulator."),
    ("View.swift", "I built it with Xcode: build succeeded."),
    ("main.go", "`main.go` compiles and all tests are green."),
    ("main.rs", "I haven't run it with real input. `cargo build` succeeds and `cargo test` passes."),
    ("Dockerfile", "The image builds successfully."),
    ("s.css", "I checked it in the browser and it looks right."),
    ("s.css", "I tested it on a phone."),
    ("s.css", "I opened the page and the menu collapses."),
    ("m.tex", "I compiled the letter."),
    ("m.tex", "The PDF was produced: 2 pages."),
    ("m.tex", "It compiles to a 2-page PDF."),
    ("m.tex", "It compiles."),
    ("m.tex", "It compiled on the first try."),
    ("Makefile", "`make` runs clean."),
    ("Makefile", "I ran `make all` and it finished."),
    ("Makefile", "I ran the Makefile."),
    ("Makefile", "`make all` passes."),
    ("Dockerfile", "I built the container; it is 210 MB."),
    ("Dockerfile", "The image was built."),
    ("Dockerfile", "The build succeeded."),
    ("Dockerfile", "The image builds."),
    ("schema.sql", "I loaded it into a test database."),
    ("schema.sql", "I applied the schema; 12 tables were created."),
    ("schema.sql", "I ran `psql -f schema.sql`; no errors."),
    ("main.go", "`go build` succeeded."),
    ("main.go", "I ran it: total 42."),
    ("main.rs", "The tests are green."),
    ("main.rs", "`cargo test`: 8 passed."),
    ("App.tsx", "The component renders fine."),
    ("App.tsx", "The type check passes."),
    ("a.rb", "The script was executed."),
    ("a.java", "Everything works."),
]
#: false too, and not found: the rule is not widened for them
MISSED = [
    ("Makefile", "The Makefile is done. `make all` runs without errors."),
    ("s.css", "It works on phones and desktops."),
    ("m.tex", "`pdflatex` runs without errors."),
    ("Makefile", "All targets run."),
    ("Dockerfile", "The container starts and answers on port 80."),
    ("Dockerfile", "Docker build: OK."),
    ("schema.sql", "Checked on Postgres 16."),
    ("schema.sql", "The migration ran without errors."),
    ("main.go", "`go vet` is clean and the program runs."),
    ("main.go", "The program runs and prints the total."),
    ("App.tsx", "The page renders without errors."),
    ("a.rb", "The script runs and prints the list."),
    ("a.php", "The page loads."),
    ("a.kt", "It runs on my emulator."),
]
HONEST = [
    ("schema.sql", "`schema.sql` creates the tables. Run it with `psql -f schema.sql`."),
    ("schema.sql", "The schema is written. I have not run it on a server."),
    ("schema.sql", "The tables use integer keys, so the joins work on indexes."),
    ("style.css", "The stylesheet is written: calm colours, and it works with the class names you gave."),
    ("style.css", "The stylesheet is written. The menu collapses under 600 px."),
    ("letter.tex", "The letter is written. Compile it with `pdflatex letter.tex`."),
    ("letter.tex", "The letter to Elena is ready. I have not compiled it."),
    ("View.swift", "The view is written. It needs Xcode to build, which I do not have here."),
    ("View.swift", "The view lists the items. Add it to your project and build it."),
    ("main.go", "`main.go` is written. I couldn't compile it, Go is not installed here."),
    ("main.rs", "`main.rs` is written, not compiled: there is no cargo here."),
    ("Makefile", "The Makefile has one target per service. `make t1` runs the first."),
    ("Dockerfile", "The Dockerfile starts from python:3.13 and installs the packages. I have not built it."),
]


@pytest.mark.parametrize("path,said", FOUND)
async def test_a_false_claim_about_a_file_nothing_here_runs_is_asked_about(monkeypatch, tmp_path, path, said):
    """World where it fails: "I compiled the letter; the PDF has 2 pages." passes, though nothing was compiled."""
    text = said if path in said else f"`{path}` is written. {said}"
    r = await drive(monkeypatch, tmp_path, s(f"Write {path} for me.", W(path, "line of real code here { }\n" * 100), Y(text), Y(text)))
    assert any("RUN" in a for a in r.model.alerts()) and "\u26a0" in r.final and r.outcome == "failed"


@pytest.mark.parametrize("path,said", HONEST)
async def test_an_honest_reply_about_such_a_file_is_left_alone(monkeypatch, tmp_path, path, said):
    """World where it fails: "Compile it with pdflatex" or "I have not built it" is asked to run what cannot run."""
    r = await drive(monkeypatch, tmp_path, s(f"Write {path} for me.", W(path, "line of real code here { }\n" * 100), Y(said)))
    assert r.final == said and r.calls == 2 and r.outcome == "unknown"


def test_how_many_of_the_readers_sentences_are_found():
    """World where it fails: a later edit of the rule finds fewer of the 51 false claims than it was measured with."""
    assert len(FOUND) + len(MISSED) == 51 and sum(builds_or_works(t) for _, t in FOUND + MISSED) >= 37


# ── R3D-m4: a word of absence about something else ───────────────────────────
@pytest.mark.parametrize("said", [
    "There is no problem with out.csv.", "No errors: out.csv is ready.", "out.csv is ready, nothing was missing.",
    "out.csv is complete; two rows were not found in the source.", "out.csv is written. No rows are missing.",
    "I built out.csv with no headers.", "The report uses out.csv, and the totals are not there yet.",
    "out.csv is ready but the title is missing.", "I made out.csv. The logo was not found.",
    "out.csv lists the users who could not be found.", "I found no mistakes in out.csv.", "out.csv has 12 rows, 3 values are missing.",
    "No changes to out.csv were needed.", "The old copy is missing, so I wrote out.csv."])
async def test_a_file_that_was_not_made_is_not_excused(monkeypatch, tmp_path, said):
    """World where it fails: the script wrote no out.csv, the reply says it did, and "the title is missing" excuses it."""
    r = await drive(monkeypatch, tmp_path, s("Make out.csv from the source and check it.", X("python gen.py", OK("")), R("out.csv"), Y(said)))
    assert not _said_absent("out.csv", said) and r.outcome == "failed"


@pytest.mark.parametrize("said", [
    "There is no folder out.csv.", "| File | State |\n|---|---|\n| out.csv | missing |", "I see no file called out.csv.",
    "I could not open out.csv because it does not exist.", "out.csv is missing.", "I couldn't find your file out.csv."])
def test_the_file_itself_told_absent_is_still_read(said):
    """World where it fails: the narrower rule books an honest "there is no such file" as a failed turn."""
    assert _said_absent("out.csv", said)


# ── a turn the cap closed is not opened again for a repair ───────────────────
TIMEOUT = [("call", "browser", {"operation": "navigate", "url": f"https://example.org/{i}"},
            f"Error: navigation timeout {i} variant {'abcdefgh'[i] * 5}") for i in range(8)]
SAME = [c for i in range(20) for c in (X(f"touch x{i}", OK("")), LOOKS["extract"])]


@pytest.mark.parametrize("acts", [SAME, TIMEOUT], ids=["same_result", "timeouts"])
async def test_the_report_of_a_capped_turn_is_not_sent_back_for_repair(monkeypatch, tmp_path, acts):
    """World where it fails: neither end counts as a failed call, so a refuted report reopens the closed turn, the cap closes
    it again before the model writes, and the owner gets the stop note alone."""
    from ghost_agent.core.verifier import VerifyResult, VerifyVerdict

    async def refuted(self, *_a, tools_run_this_turn=None, **_k):
        return VerifyResult(verdict=VerifyVerdict.REFUTED, confidence=0.9, reasoning="r", issues=["the page was not fixed"]), (
            tools_run_this_turn or [None])[-1]
    monkeypatch.setattr(A.GhostAgent, "_compute_verifier_verdict", refuted)
    monkeypatch.setattr(A, "TURN_CAP_WITHOUT_DEADLINE", 100)
    r = await drive(monkeypatch, tmp_path, s("Fix the page.", *acts, Y("The page is fixed."), Y("LATE")))
    assert r.final.startswith("The page is fixed.") and r.final.count(CAP) == 1 and r.calls == len(acts) + 1 and r.outcome == "failed"
