"""§5AV, slice `notes`: what the finalize step adds to a finished answer, or cuts out of it.

Tables with both sides (what must stay silent, what must still be said), then the real loop with a scripted model."""
import json

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import code_claims as CC
from ghost_agent.core import link_grounding as LG
from ghost_agent.core import quote_bound as QB
from ghost_agent.core import reply_tap as RT
from ghost_agent.tools.outcome import OutcomeStatus, ToolOutcome
from tests import test_5au_steer as S
from tests.test_4uy_code_claims import _b, _run, _w

OK, BAD = S.OK, S.BAD
D = "bench_run/code-x/durations.py"
SRC = "def parse(s):\n    return 1\n"
DONE = "Done. I tested it and it works: all checks pass."
IMP = 'import sys; sys.path.insert(0,"bench_run/code-x"); from durations import parse; '
TRAIN = "import torch\nfrom model import Net\nprint(Net())\n"
PAGE = "<html><script>let a=1</script></html>"
PW = ("from playwright.sync_api import sync_playwright\nfrom pathlib import Path\nwith sync_playwright() as p:\n"
      "    page = p.chromium.launch().new_page()\n    page.goto(Path('game.html').resolve().as_uri())\n    print('PASS')\n")


def W(path=D, text=SRC):
    return _w(path, text)


def X(cmd, out="ok", code=0, **args):
    args = {**({"command": cmd} if cmd else {}), **args}
    return {"name": "execute", "arguments": args, "content": ToolOutcome(
        f"--- COMMAND RESULT ---\nEXIT CODE: {code}\nSTDOUT/STDERR:\n{out}",
        status=OutcomeStatus.OK if code == 0 else OutcomeStatus.FAILED, call_args=args)}


def H(body):
    return f"python3 - <<'EOF'\n{body}\nEOF"


def JOB(cmd):
    return _run("start", "tr", cmd, lifetime="job")


# ── N-1: the never-run alert ─────────────────────────────────────────────────
RAN = {
    # the nine real alarms of L-1: a heredoc, `python -c`, a job, a module imported by the script that ran
    "heredoc, one line": [W(), X(H(IMP + "print(parse('1h'))"))],
    "heredoc, many lines": [W(), X(H(IMP.replace("; ", "\n")))],
    "-c, one line": [W(), X(f"python3 -c '{IMP}print(1)'")],
    "output names an expected error": [W(), X(H(IMP), "OK '' -> ValueError: empty (as expected)\nall OK")],
    "output counts no errors": [W(), X(H(IMP), "12 passed, 0 failed, 0 errors")],
    "folder in a variable": [W(), X(H("import sys\nd='bench_run/code-x'\nsys.path.insert(0,d)\nfrom durations import parse"))],
    "chdir": [W(), X(H("import os,sys\nos.chdir('bench_run/code-x')\nsys.path.insert(0,'.')\nimport durations as d"))],
    "importlib, path in a variable": [W(), X(H(
        f"import importlib.util as u\np='{D}'\ns=u.spec_from_file_location('d',p)\nm=u.module_from_spec(s)\ns.loader.exec_module(m)"))],
    "module of the script that ran": [W("model.py"), W("train.py", TRAIN), X("python3 train.py", "epoch 1 val error 0.03\nerror: 0.02")],
    "module of a job collected": [W("model.py"), W("train.py", TRAIN), JOB("python3 train.py"), _run(
        "collect", "tr", text="[run tr exited exit=0]\nEXIT CODE: 0\nloss", lifetime="job")],
    "a job's status says exit 0": [W("train.py"), JOB("python3 train.py"), _run(
        "status", "tr", text="[run tr exited exit=0]\nloss", lifetime="job")],
    "a shell variable": [W("a.py"), X('F=a.py; python3 "$F"')],
    "a module without its ending": [W("lib/x.js", "module.exports=1"), W("t.js", "const a=require('./lib/x')"), X("node t.js", "1")],
    "a joined folder": [W("lib/x/a.py"), X(H("import os,sys\nsys.path.insert(0,os.path.join(os.getcwd(),'lib','x'))\nfrom a import f"))],
    "a failing output, then a clean run": [W("a.py"), X("python3 a.py | tail -1", "1 failed"), X("python3 a.py", "3 passed")],
    "coverage": [W("a.py"), X("coverage run a.py")],
    "a caught error printed": [W("a.py"), X(H("from a import f\ntry: f()\nexcept TypeError as e: print('TypeError:', e)"), "TypeError: bad\nall good")],
}
NOT_RAN = {
    "written only": [W()],
    "listed": [W(), X("ls -la bench_run/code-x", "durations.py")],
    "printed": [W(), X(f"cat {D}")],
    "read by a program": [W(), X(H(f"print(len(open('{D}').read()))"))],
    "syntax check only": [W(), X(f"python3 -m py_compile {D}")],
    "another script ran": [W("a.py"), W("b.py", "print(1)"), X("python3 b.py")],
    "named in a comment": [W("a.py"), W("b.py", "print(1)"), X("python3 b.py  # then a.py")],
    "the import failed and was caught": [W(), X(H("try:\n    from durations import parse\nexcept Exception as e:\n    print(e)"),
                                               "ModuleNotFoundError: No module named 'durations'")],
    "failed": [W("a.py"), X("python3 a.py", "Traceback (most recent call last):\nValueError: x", 1)],
    "passed, then edited": [W("a.py"), X("python3 a.py"), W("a.py")],
    "passed, then crashed on other input": [W("a.py"), X("python3 a.py 1"), X("python3 a.py 2", "KeyError: 'id'", 1)],
    "passed, then the same command failed": [W("a.py"), X("python3 a.py"), X("python3 a.py", "stopped", 1)],
    "masked": [W("a.py"), X("python3 a.py || true", "Traceback")],
    "job failed": [W("a.py"), JOB("python3 a.py"), _run("collect", "tr", status=OutcomeStatus.FAILED,
                                                       text="[run tr exited exit=1]\nEXIT CODE: 1\nboom", lifetime="job")],
    "bad input after a good run (accepted false alarm)": [W("c.py"), X("python3 c.py ok"), X("python3 c.py no", "no such file", 2)],
    "an import on a known path that failed and was caught": [W("lib/a.py"), X(H(
        "import sys\nsys.path.insert(0,'lib')\ntry:\n    import a\nexcept Exception as e: print(repr(e))"), "ImportError('no f in b')")],
    "copied": [W("a.py"), X("scp a.py box:/srv/")],
    "given to another program": [W("a.py"), X("python3 tools/fmt.py a.py")],
    "given to an uploader": [W("a.py"), X("python3 upload.py --file a.py")],
    "a process that prints it": [W("a.py"), X(H("import subprocess\nsubprocess.run(['cat','a.py'])"))],
    "a process that checks it": [W("a.py"), X(H("import subprocess\nsubprocess.run(['python3','-m','py_compile','a.py'])"))],
    "the same name in another folder": [W("new/a.py"), X("cd /opt/old && python3 -c 'from a import f'")],
    "the same name on another path": [W("new/a.py"), X(H("import sys\nsys.path.insert(0,'/opt/old')\nfrom a import f"))],
    "a name inside a library": [W("parse.py"), X("python3 -c 'from urllib import parse; print(1)'")],
    "an installed package of the name": [W("proj/requests.py"), X("python3 -c 'import requests'")],
    "a folder variable bound twice": [W("lib/a.py"), X(H("import sys\nd='lib'\nd=sys.argv[1]\nsys.path.insert(0,d)\nfrom a import f"))],
    "exit 0 with a traceback": [W("a.py"), X(H("from a import f"), "Traceback (most recent call last):\nTypeError: x")],
    "exit 0 with a failed test": [W("a.py"), X("python3 a.py | tail -3", "2 passed, 1 failed")],
    "exit 0 with FAILED": [W("lib/a.py"), X(H("import sys\nsys.path.insert(0,'lib')\nfrom a import f"), "FAILED: got 3")],
    "a job's logs": [W("train.py"), JOB("python3 train.py"), _run("logs", "tr", text="CUDA out of memory", lifetime="job")],
    "a job's status is not over": [W("train.py"), JOB("python3 train.py"), _run("status", "tr", text="[run tr running]", lifetime="job")],
    "a job's status says exit 1": [W("train.py"), JOB("python3 train.py"), _run("status", "tr", text="[run tr exited exit=1]", lifetime="job")],
    "a job's log file listed": [W("train.py"), JOB("python3 train.py > out.log"), X("ls -l out.log", "0 out.log")],
    "a job's output file shows a crash": [W("train.py"), JOB("python3 train.py > out.log"),
                                          X("cat out.log", "Traceback (most recent call last):\nKeyError: 'x'")],
    "a page checked and broken": [W("game.html", PAGE), _b("file:///workspace/game.html", False)],
}


@pytest.mark.parametrize("name", RAN)
def test_code_that_ran_draws_no_alert(name):
    """World where it fails: code a passing command ran is called never run because the command's form is not known."""
    assert CC.unbacked_claim(DONE, RAN[name])[0] == "" and CC.unbacked_claim_directive(DONE, RAN[name]) == ""
    assert CC.unbacked_claim_note(DONE, RAN[name])[0] == ""


@pytest.mark.parametrize("name", NOT_RAN)
def test_code_that_did_not_run_still_does(name):
    """World where it fails: "it was mentioned" is taken for "it ran"."""
    assert CC.unbacked_claim(DONE, NOT_RAN[name])[0] and CC.unbacked_claim_directive(DONE, NOT_RAN[name])


def test_the_done_gate_is_as_strict_as_before():
    """World where it fails: the lenient reading that silences an alert also closes a task."""
    assert CC.unbacked_code_writes(RAN["folder in a variable"])[0] == [D]
    assert CC.unbacked_code_writes(RAN["a job's status says exit 0"])[0] == ["train.py"]


def test_a_running_job_is_running_and_not_never_run():
    """World where it fails: a job started for the file has no "still running" state."""
    rows = [W("train.py"), JOB("python3 train.py")]
    claim, never, _failed = CC.unbacked_claim("I tested it and it works.", rows)
    assert claim and never == ["train.py"]
    note = CC.unbacked_claim_note("I tested it and it works.", rows)[0]
    assert note and "never run" not in note
    assert CC.unbacked_claim_note("The loader is tested. I started the training as job `tr`.", rows)[0] == ""


# ── N-2: the way out the alert offers ────────────────────────────────────────
@pytest.mark.parametrize("reply,out", [
    ("I tested it with `make check`: all pass.", True),
    ("Tested:\n```sh\nmake check\n```\nall pass.", True),
    ("I tested it with `make install`: all pass.", False),       # not in the records
    ("I tested it with `ls -la build`: all pass.", False),       # ran, but runs no program
    ("I tested it: all pass.", False),
])
def test_naming_a_passing_command_clears_the_alert(reply, out):
    """World where it fails: the alert says "name that command" and naming it changes nothing."""
    rows = [W("a.py"), X("make check", "12 passed"), X("ls -la build")]
    assert (CC.unbacked_claim(reply, rows)[0] == "") is out


def test_naming_a_command_that_ran_before_the_write_does_not_clear_it():
    """World where it fails: an old run vouches for a newer file; or a failed file is talked away."""
    assert CC.unbacked_claim("Tested with `make check`: it works.", [X("make check"), W("a.py")])[0]
    assert CC.unbacked_claim("Tested with `make check`: it works.", [
        W("a.py"), X("python3 a.py", "KeyError: 'x'", 1), X("make check")])[0]


@pytest.mark.parametrize("reply", ["I tested both with `python3 b.py`; they work.", "I tested `a.py`; it works. `python3 b.py` prints 1."])
def test_naming_a_command_that_ran_another_file_does_not_clear_it(reply):
    """World where it fails: any passing command vouches for every file of the request."""
    assert CC.unbacked_claim(reply, [W("a.py"), W("b.py", "print(1)"), X("python3 b.py", "1")])[1] == ["a.py"]


# ── N-3: whose claim is it ───────────────────────────────────────────────────
@pytest.mark.parametrize("reply", [
    "All you pass is the path of the folder.", "All you pass is its name.", "I have not tested it.", "It is untested.",
    "Once it works, delete the old file.", "It should work on Python 3.10.", "A working directory is needed.",
    "Nothing was tested.",
    "I wrote it but I did not run it.",
    "Run it to see if it works.",
    "The script is in `a.py`; please test it.",
])
def test_a_sentence_that_claims_nothing_about_the_new_file(reply):
    """World where it fails: the word "pass" or "working" is enough, whatever the sentence is about."""
    assert CC.unbacked_claim(reply, [W("a.py", "x = 1\n")])[0] == ""


@pytest.mark.parametrize("reply", [
    "I tested it and it works.",
    "All tests pass.",
    "Everything passes now.",
    "The script works.",
    "The parser is working.",
    "The build passes.",
    "It is tested with six inputs.",
    "The new version runs cleanly and works.",
    "All 12 checks pass on the new version.",
    "The import works, everything is loaded.", "All the tests I wrote pass.", "All the tests you asked for pass.",
    "Everything you listed passes.", "It passed the checks on both inputs.", "The converter works.",
    "I tested it earlier with six inputs.", "This is the version I tested.",
])
def test_a_claim_about_the_new_file_still_counts(reply):
    """World where it fails: the exceptions swallow the claims."""
    assert CC.unbacked_claim(reply, [W("a.py", "def parser(): pass\nimport json\n")])[0], reply


# ── N-4: a reply that reports what the screenshot showed ─────────────────────
def _seen(text):
    return [{"name": "vision_analysis", "arguments": {"action": "verify_ui", "target": "m.png"}, "content":
             "UI VERIFICATION RESULT\n" + json.dumps({"answer": "no", "shows_problem": True, "evidence": text})}]


@pytest.mark.parametrize("reply,evidence,noted", [
    ("There is one defect: the menu covers part of the map.\n\nEverything else works: links and form.",
     "The menu overlaps the map", False),
    ("The form works. The footer text runs over the button.", "The footer text overlaps the button", False),
    ("The links work. Problem left: the red banner hides the title.", "A red banner sits over the title", False),
    ("Everything works: links and form.", "The menu overlaps the map", True),
    ("It works. The menu covered the map. I fixed that.", "The menu overlaps the map", True),
    ("Everything works. Press L and the map hides the legend.", "The menu overlaps the map", True),
    ("Everything works. The map is new.", "The menu overlaps the map", True),
    ("I fixed the menu over the map. It works.", "The menu overlaps the map", True),
    ("The menu works and the map works.", "The menu overlaps the map", True),
    ("The page works. The menu sits on the left and the map on the right.", "The menu overlaps the map", True),
    ("Everything works. The menu does not overlap the map.", "The menu overlaps the map", True),
    ("The rest works. The map is not visible under the menu.", "The menu overlaps the map", False),
    ("Everything works. The player moves with the keys and jumps over the platform.", "The player falls through the platform", True),
    ("It works. The menu no longer covers the map.", "The menu overlaps the map", True),
])
def test_the_screen_footer_only_under_a_reply_that_hides_the_problem(reply, evidence, noted):
    """World where it fails: "Contradicted by the screen" under a reply that says the same thing as the screen."""
    assert bool(CC.screen_contradiction_note(reply, _seen(evidence))) is noted


# ── N-5: links ───────────────────────────────────────────────────────────────
HAY = LG._norm("find a taverna in Kos and link it\nhttps://www.postgresql.org/about/news/released-3142/ PostgreSQL 18\n"
               "https://example.org/taverna-elena Taverna Elena, Akti Kountouriotou 5\nThe endpoint is api.open-meteo.com\n"
               "https://harbour-news.example.net/x and https://old-harbour.example/y")


@pytest.mark.parametrize("url", [
    "http://localhost:3000/callback", "http://127.0.0.1:5050/browser/", "http://192.168.1.4:8123/lovelace",
    "https://box.example.ts.net:20003/news.html", "http://nas.local/admin/index.html",
    "https://www.postgresql.org/about/news/", "https://www.postgresql.org/about", "http://10.0.0.7/x", "http://box:8080/a/b",
    "https://www.google.com/maps/search/?api=1&query=Taverna+Elena+Kos",
    "https://www.postgresql.org/about/news/released-3142/", "https://kernel.org",
])
def test_a_useful_link_stays(url):
    """World where it fails: eight of fourteen useful links are cut from finished answers."""
    reply = f"Open [this]({url}) or {url} now."
    assert LG.ground_links(reply, HAY) == (reply, [])


@pytest.mark.parametrize("url", [
    "https://kos-ferries.example/timetable/2026", "https://www.harbour-news.example/a/1",
    "https://postgresql.org.evil.example/docs/18/", "https://notpostgresql.org/docs/18/",
    "https://www.google.com/maps/search/?api=1&query=Taverna+Markos+Kalymnos",
    "https://search.example/?q=", "https://search.example/find?id=12", "https://harbour.example/docs/18/index.html",
    "https://a.example/report.pdf", "https://kos.example/timetable?island=kos", "https://www.postgresql.org/docs/99/index.html",
    "https://www.google.com/maps/search/?api=1&query=Tav", "https://user@harbour.example/x/y",
])
def test_an_invented_page_on_an_unseen_host_goes(url):
    """World where it fails: a source nobody read is cited as one."""
    out, removed = LG.ground_links(f"See [the page]({url}) for more.", HAY)
    assert removed == [url] and url not in out and "the page" in out


# ── n6, n7, n9, n10 ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("text", [
    "The tag `<tool_response>` wraps what a tool returned. It is closed after the text.",
    "The tag <tool_response> wraps what a tool returned.\n\nMore text.",
    "```\n<tool_response>\n```\nThat is the mark.",
    "The line `--- EXECUTION RESULT ---` opens the output.\n\nThe exit code follows.",
    "The banner --- EXECUTION RESULT --- opens the output of a command.",
])
def test_a_text_about_the_marks_is_kept_whole(text):
    """World where it fails: naming a mark cuts the answer from there to its end."""
    assert A._scrub_result_echo(text) == text and A._scrub_turn_reply(text) == text


@pytest.mark.parametrize("text,left", [
    ("Done.\n<tool_response>\nsecret\n</tool_response>\nBye.", "Done.\n\nBye."),
    ("Done.\n<tool_response>\nsecret", "Done.\n"),
    ("Done. <tool_response>{\"secret\": 1}</tool_response> Bye.", "Done.  Bye."),
    ("Done.\n--- EXECUTION RESULT ---\nEXIT CODE: 0\nsecret\n------------------------\nBye.", "Done.\n\nBye."),
    ("Done.\n--- EXECUTION RESULT ---\nEXIT CODE: 0\nsecret", "Done.\n"),
    ("Here: <tool_response>EXIT CODE: 0 secret</tool_response> Bye.", "Here:  Bye."),
    ("Here: --- EXECUTION RESULT --- EXIT CODE: 0 secret", "Here: "),
    ("```\n<tool_response>\nsecret\n</tool_response>\n```", "```\n\n```"),
    ("**Result** <tool_response>file: secret\n</tool_response>", "**Result** "),
    ("Use `x`.\n<TOOL_RESPONSE id=\"1\">\nsecret\n</TOOL_RESPONSE>", "Use `x`.\n"),
])
def test_a_copied_tool_result_still_goes(text, left):
    """World where it fails: the raw result of a tool is shown to the owner."""
    assert A._scrub_result_echo(text) == left


@pytest.mark.parametrize("reply,content,noted", [
    ("Open http://localhost:8100/ and press Play.", "[run web started — server in the workspace, port 8100, r1]", True),
    ("Start Grafana, then open http://localhost:3000 in your browser.", "[run web started — server, port 8100, r1]", False),
    ("Open http://localhost/ to see it.", "[run web started — server, port 8100, r1]", False),
])
def test_the_localhost_note_is_about_a_port_this_request_served(reply, content, noted):
    """World where it fails: "opens only on the agent's own machine" about a program on the owner's computer."""
    assert bool(CC.local_link_note(reply, [{"name": "run", "arguments": {}, "content": content}])) is noted


# ── n8 ───────────────────────────────────────────────────────────────────────
_CALL = "<tool_call>\n<function=execute>\n<parameter=command>ls</parameter>\n</function>\n</tool_call>"


@pytest.mark.parametrize("text,masked", [
    ("`<tool_call>` opens a call, `</tool_call>` closes it.", 2),
    ("The name goes in `<function=execute>`.", 1),
    (_CALL, 0),
    ("`" + _CALL.replace("\n", "") + "`", 0),
    ("``<tool_call>``", 0),
    ("`<function=execute>`\n<parameter=command>ls</parameter>\n</function>", 0),
    ("`<tool_call>`\n<function=execute>\n</function>\n`</tool_call>`", 0),
    ("`<table>` and `<tools>`", 0),
])
def test_only_a_span_with_one_tag_is_a_name(text, masked):
    """World where it fails: a whole call in backticks changes how it is read, or a tag's name is parsed as a call."""
    tokens = {}
    out = A._mask_coded_tags(text, tokens)
    assert len(tokens) == masked and A._unmask_value(out, tokens) == text


# ── n11, n12: quotes ─────────────────────────────────────────────────────────
SOURCE = "PostgreSQL 18 was released on September 25, 2025, with asynchronous I/O."
ROWS = [{"content": SOURCE}]
EVIDENCE = QB.evidence_text([SOURCE])


@pytest.fixture
def hidden(monkeypatch):
    monkeypatch.setattr(QB, "marks_shown", lambda: False)


@pytest.mark.parametrize("reply,shown", [
    ('The page says: [src: "PostgreSQL 18 was released"]', 'The page says: "PostgreSQL 18 was released"'),
    ("Write `[src: page name]` after a claim.", "Write `[src: page name]` after a claim."),
    ('The port is `08:00 [src: "PostgreSQL 18"]`.', "The port is `08:00`."),
    ("Use `x [src: page]` now.", "Use `x` now."),
    ('Don`t wait [src: "PostgreSQL 18"]`.', "Don`t wait`."),
    ('Use `[ src: "PostgreSQL 18" ]x` now.', "Use `x` now."),
    ('```\ny = x[src:n]\nz [src: "PostgreSQL 18"]\n```', "```\ny = x[src:n]\nz \n```"),
    ('The page says: [src: "PostgreSQL 18', "The page says:"),
    ('Released in 2025 [src: "September 25, 2025"].', "Released in 2025."),
])
def test_the_streamed_form_and_the_plain_form_agree(hidden, reply, shown):
    """World where it fails: streamed, "The page says:" ends with nothing, and `[src: page]` becomes an empty span."""
    assert QB.apply_quotes(reply, EVIDENCE)[0] == shown
    assert QB.check_reply_append(reply, ROWS, [])[0] == shown


@pytest.mark.parametrize("quote,shown", [("PostgreSQL 18 was released", True), ("Kos has a metro line", False)])
def test_the_live_view_goes_on_after_a_quote_and_shows_only_a_found_one(quote, shown):
    """World where it fails: the stream shows a quote that is in no source, or stops until the answer is complete."""
    reply = f'The page says: [src: "{quote}"]\n\nMore text follows here.'
    tap = RT.ReplyTap("r1", "m", 1, hold_chars=5)
    tap.quote_view, tap.quote_sources = True, lambda: EVIDENCE
    tap.begin_generation(unsafe=lambda t: False)
    for i in range(1, len(reply) + 1):
        tap.feed(reply[:i])
    assert (quote in tap.sent) is shown and "[src" not in tap.sent and "More text follows" in tap.sent
    assert QB.check_reply_append(reply, ROWS, [])[0].startswith(tap.sent)


@pytest.mark.parametrize("before,after,hole", [
    ("The page says ", ", and it lists the features.", True),
    ("It returned ", ".", True),
    ("It is free, the page says ", ".", False),
    ("The page says ", " $59 for adults.", False),
    ("Kos has 33,000 residents ", ", and a harbour.", False),
])
def test_a_quote_the_sentence_needs_leaves_a_word_when_it_is_not_found(hidden, before, after, hole):
    """World where it fails: "The page says, and it lists the features." — or a gap is announced in a whole sentence."""
    out = QB.apply_quotes(f'{before}[src: "Postgres came out one autumn day"]{after}', EVIDENCE)[0]
    assert (QB.HOLE_UNVERIFIED.strip() in out) is hole and "[src" not in out


# ── the real loop ────────────────────────────────────────────────────────────
def _tap_text(tap, final):
    frames, shown = [], ""
    while not tap.queue.empty():
        frames.append(tap.queue.get_nowait())
    for f in frames + tap.finish(final):
        for line in f.decode().split("\n"):
            if line.startswith("data: {"):
                d = json.loads(line[6:])
                shown = "" if (d.get("ghost") or {}).get("retract") else shown
                shown += "".join((c.get("delta") or {}).get("content") or "" for c in d["choices"])
    return shown.strip()


async def _turn(monkeypatch, tmp_path, script, stream):
    tap = RT.ReplyTap("web-au1", "m", 1)
    token = RT.reply_tap_context.set(tap if stream else None)
    try:
        r = await S.drive(monkeypatch, tmp_path, {"ask": "Write a small script for me and test it.", "script": script},
                          stream=stream)
    finally:
        RT.reply_tap_context.reset(token)
    r.view = _tap_text(tap, r.final) if stream and not r.streamed else r.final
    return r


def _write(path, text):
    return ("call", "file_system", {"operation": "write", "path": path, "content": text})


@pytest.mark.parametrize("stream", [False, True])
async def test_loop_a_tested_module_is_delivered_as_written(monkeypatch, tmp_path, stream):
    """World where it fails: one more model call, a footer "never run", and the turn booked as failed (L-1)."""
    reply = "Done: `durations.py` parses hours. I tested it with six inputs and all of them pass."
    r = await _turn(monkeypatch, tmp_path, [
        _write(D, SRC), ("call", "execute", {"command": H(IMP + "print(parse('1h'))")}, OK("OK '' -> ValueError: empty")),
        ("say", reply)], stream)
    assert (r.view, r.calls) == (reply, 3) and r.outcome != "failed"


@pytest.mark.parametrize("stream", [False, True])
async def test_loop_an_untested_module_is_still_marked(monkeypatch, tmp_path, stream):
    """World where it fails: the footer or the failed outcome is lost on one delivery path."""
    r = await _turn(monkeypatch, tmp_path, [
        _write(D, SRC), ("call", "execute", {"command": "ls"}, OK("bench_run"))] + [("say", DONE)] * 4, stream)
    assert "the records show it was never run" in r.view and r.outcome == "failed"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reply", [
    "Row, row to Kos\n\nRow, row to Kos\n\n```c\nx();\n\nx();\n```",
    "`<tool_call>` opens a call. `</tool_call>` closes it. Nothing else is needed.",
    "The tag `<tool_response>` wraps a result.\n\nIt is closed after the text.",
    "A 4K frame has 8,294,400 pixels. Pixels are counted as width times height, measured per frame.",
    "Set the redirect URL to http://localhost:3000/callback and click Save.",
])
async def test_loop_an_ordinary_answer_arrives_as_written(monkeypatch, tmp_path, stream, reply):
    """World where it fails: a repeat is dropped, a named tag is run as a broken call or cuts the text, a note is added."""
    r = await _turn(monkeypatch, tmp_path, [("say", reply)], stream)
    assert (r.view, r.calls) == (reply, 1) and r.outcome != "failed"


def test_a_paragraph_written_beside_the_call_and_again_is_said_once():
    """World where it fails: without the paragraph dedupe, the opening the model wrote beside a call and repeated
    in its answer is delivered twice."""
    head = "The register lists two founding dates for this building, 1873 and 1875."
    body = "The building stands on its original site near the harbour of Kos. " * 5
    from ghost_agent.core.reply_smoothing import drop_pre_tool_segments
    out = drop_pre_tool_segments(f"{head}\n\n{head}\n\n{body.strip()}", [head])
    assert out.count(head) == 0 and body.strip() in out
    assert drop_pre_tool_segments(f"{head}\n\n{head}\n\nYes.", [head]) == f"{head}\n\nYes."
    assert drop_pre_tool_segments("Kos has a harbour\nand a castle.\n\nKos has a harbour and a castle.",
                                  ["Kos has a harbour\nand a castle."]) == "Kos has a harbour and a castle."
    assert drop_pre_tool_segments("La la\n\nLa la\n\nEnd", [head]) == "La la\n\nLa la\n\nEnd"


_REPORT_RUNS = ["12 failed logins from 10.0.0.4", "sync    FAILED", "sent 100, 3 failed", "loaded 9,980 rows, 20 failed validation",
                "2 failed, retried, all ok", "Traceback (most recent call last): 14 times", "checked 40 links: 38 ok, 2 failed",
                "Traceback (most recent call last):\n  File \"a.py\", line 2\nKeyError: 'x'\nrefused as expected, 5 cases ok"]
_FAILED_RUNS = ["1 failed, 3 passed in 0.10s", "1 failed in 0.10s", "FAILED test_a.py::test_x - assert", "FAILED (failures=1)",
                "2 passed, 1 failed", "Traceback (most recent call last):\n  File \"a.py\", line 2\nKeyError: 'x'"]


@pytest.mark.parametrize("out, bad", [(o, False) for o in _REPORT_RUNS] + [(o, True) for o in _FAILED_RUNS])
def test_a_report_about_failures_is_not_a_failed_run(out, bad):
    """World where it fails: a script that COUNTS failed logins ran fine and is called broken — or a failing suite
    behind an exit 0 earns credit."""
    from ghost_agent.core.code_claims import _unbacked_claim
    rows = [{"name": "file_system", "content": "SUCCESS: Wrote 900 chars to 'logins.py'.", "args": {"operation": "write", "path": "logins.py", "content": "print(1)\n" * 60}},
            {"name": "execute", "content": "EXIT CODE: 0\nSTDOUT/STDERR:\n" + out, "args": {"command": "python3 logins.py"}}]
    claim, never, failed, _ = _unbacked_claim("I ran it and it works.", rows)
    assert bool(claim and (never or failed)) is bad, (claim, never, failed)


@pytest.mark.parametrize("cmd, clears", [("make test", True), ("make lint", False), ("npm run build", True), ("make deploy", False)])
def test_only_a_command_that_tests_clears_the_alarm(cmd, clears):
    """World where it fails: naming the linter or the deploy counts as having tested the new file."""
    from ghost_agent.core.code_claims import _names_a_passing_run
    rows = [{"name": "execute", "content": "EXIT CODE: 0\nok", "args": {"command": cmd}}]
    assert _names_a_passing_run(f"I tested it with `{cmd}`; it works.", rows, -1) is clears


def test_a_slice_in_inline_code_is_kept_on_both_paths():
    """World where it fails: `buf[src:n]` reaches the owner as `buf`: wrong code, and nothing says so."""
    from ghost_agent.core import quote_bound as Q
    text = "Use `buf[src:n]` and `row[src:end]` here."
    f = Q.MarkerFilter()
    streamed = "".join(f.feed(text[i:i + 3]) for i in range(0, len(text), 3)) + f.finish()
    assert streamed == text
    assert Q.apply_quotes(text, [])[0] == text


def test_joined_literals_are_read_in_linear_time():
    """World where it fails: twelve literals with wide gaps and no comma hold the event loop for seconds."""
    import time
    from ghost_agent.core.code_claims import _literal_path
    t0 = time.perf_counter()
    _literal_path("os.path.join(" + ("'a'" + " " * 12) * 30 + "!", None, "")
    assert time.perf_counter() - t0 < 0.5
    assert _literal_path("os.path.join('lib', 'core')", None, "") == "lib/core"
