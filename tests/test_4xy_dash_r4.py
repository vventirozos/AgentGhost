"""§4XY r4 — the third reader's findings on the dashboard's tiles and page, each as the behaviour it should have."""
import json
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from ghost_agent.core import step_preview as sp  # noqa: E402

W = "correct-horse-battery"


def rows(tool, args, res, how=""):
    out = sp.previews([{"tool": tool, "args": args, "result": res, "how": how}])
    return out[0]["rows"] if out else None


def shown(r):
    return "\n".join(x[1] for x in r or [])


# ── an edit: the name of the changed value can stand on a line that did not change ──────────────

@pytest.mark.parametrize("old,new", [
    ("db:\n  password: >-\n    old-value-here\n  port: 5432", f"db:\n  password: >-\n    {W}\n  port: 5432"),
    ('SECRET_KEY = (\n    "old-value-here"\n)', f'SECRET_KEY = (\n    "{W}"\n)'),
    ('"api_keys": [\n  "old-value-here"\n]', f'"api_keys": [\n  "{W}"\n]'),
])
def test_an_edit_is_hidden_when_an_unchanged_line_names_the_secret(old, new):
    r = rows("file_system", {"operation": "replace", "path": "conf.yaml", "old_string": old, "new_string": new}, "OK")
    assert W not in shown(r) and "old-value-here" not in shown(r)
    assert r == [["cmd", "conf.yaml"], ["add", sp.HIDDEN]]


def test_an_edit_that_takes_a_secret_out_is_hidden_too():
    r = rows("file_system", {"operation": "replace", "path": "conf.yaml", "old_string": "password: " + W, "new_string": "port: 5432"}, "OK")
    assert r == [["cmd", "conf.yaml"], ["add", sp.HIDDEN]]


def test_an_ordinary_edit_still_shows_what_changed():
    r = rows("file_system", {"operation": "replace", "path": "a.py", "old_string": "x = 1\ny = 2\nz = 3", "new_string": "x = 1\ny = 5\nz = 3"}, "OK")
    assert r == [["cmd", "a.py"], ["del", "y = 2"], ["add", "y = 5"]]


# ── the rule itself: one case per part, so that no part can be switched off unseen ────────────

@pytest.mark.parametrize("text", [
    "GET /f?sig=abcdefgh1234 200",                                 # a signed link, 12 characters
    "the service answered: Bearer abcdefghijkl1234",
    "Cookie: theme=dark",
    "< Set-Cookie: a=b",
    "HOME=/root\nLANG=C\nSHELL=/bin/sh",                           # three lines of an environment
    "A" * 64 + "\n" + "B" * 64,                                    # two lines of key material
    "password: 12345678",                                          # a password may be a number
    "pin: 4821",
    '{"next_page_token": null, "password": "hunter2"}',            # a later name on the same line
    "key: x://9f8a7b6c5d4e3f2a",
    "DB_PASS: " + W,                                               # not a test runner's `PASS:` line
    "services:\n  db:\n    environment:\n      SMTP_PASS: " + W,
    "password:\n  " + W,
])
def test_text_that_reads_as_settings_or_credentials(text):
    assert sp._sensitive(text) is True


@pytest.mark.parametrize("text", [
    "HOME=/root\nLANG=C",                                          # two lines are not an environment
    "A" * 64,                                                      # one long line is not key material
    "PASS: test_login_works",
    "  PASS: test_token_refresh",
    "max_tokens=128000",
    "client = Client(model=name, max_tokens=4096)",
    "# PASS:  5",                                                  # automake's summary
    "[1/3] PASS: test_login",
    "test_a.py PASS: 3",
    "Claude-Session: https://example.org/code/session_013PDRWWxXW788VBm1WbiaQ3",
    "session: https://example.org/s/abc123def456",
    "compass = north-east",                                        # a short key word inside another word
    "monkey: banana1234",
    "key: description",                                            # an everyday word: only a value shaped like a key
])
def test_everyday_text_is_not_taken_for_a_credential(text):
    assert sp._sensitive(text) is False


def test_a_link_that_carries_a_key_is_still_hidden_after_a_session_name():
    assert sp._sensitive("session: https://example.org/s?token=abcdefgh1234") is True


def test_a_git_log_of_this_repository_is_shown():
    log = ("commit aaacaee3\nAuthor: Elena <elena@example.org>\n\n    Dashboard: review fixes\n\n"
           "    Claude-Session: https://example.org/code/session_013PDRWWxXW788VBm1WbiaQ3\n")
    r = rows("execute", {"command": "git log -1"}, "EXIT CODE: 0\nSTDOUT/STDERR:\n" + log)
    assert sp.HIDDEN not in shown(r) and "Dashboard: review fixes" in shown(r)


def test_a_long_text_is_asked_at_its_end_too():
    text = "an ordinary line of output\n" * 1600 + "password: " + W           # more than twice what is read
    assert len(text) > 2 * sp.READ_CHARS
    assert sp._lines(text, "out", 5, last=True) == [["out", sp.HIDDEN]]


def test_a_sentence_with_a_colon_is_not_read_as_a_setting():
    assert sp._line("Tokens: how they are counted") == "Tokens: how they are counted"
    assert sp._sensitive("Tokens: how they are counted") is True           # as a block of output it would be


def test_key_material_gives_no_row_at_all():
    assert sp._lines("-----BEGIN PRIVATE KEY-----\nabc", "out", 5) == []


# ── the command row ─────────────────────────────────────────────────────────────────────────

def test_a_masked_password_keeps_the_rest_of_the_command():
    assert sp._cmd("mysql --password=hunter2abc -e 'select 1'") == [["cmd", "$ mysql --password=[redacted] -e 'select 1'"]]
    assert sp._cmd("tool --token abcd1234 run") == [["cmd", "$ tool --token [redacted] run"]]


def test_a_command_that_starts_with_the_credential_shows_nothing_of_it():
    assert sp._cmd("APP_SECRET=" + W + " node server.js") == [["cmd", "$ …"]]


def test_a_password_inside_an_address_and_a_long_encoded_run_are_masked():
    assert sp._cmd("curl ftp://bob:hunter2@files/x") == [["cmd", "$ curl ftp://bob:[redacted]@files/x"]]
    got = sp._cmd("echo " + "Ab" * 70)[0][1]
    assert "AbAbAbAb" not in got and got.startswith("$ echo ")


# ── the step's time ─────────────────────────────────────────────────────────────────────────

def test_inside_a_call_the_stop_comes_later_than_between_calls(monkeypatch):
    monkeypatch.setattr(sp, "_until", 100.0)
    monkeypatch.setattr(sp.time, "perf_counter", lambda: 100.0 + 2 * sp.BUDGET_S)
    assert sp._late() is False
    monkeypatch.setattr(sp.time, "perf_counter", lambda: 100.0 + sp.HARD_STOP * sp.BUDGET_S)
    assert sp._late() is True


def test_only_the_first_calls_of_a_step_are_tried():
    nothing = {"tool": "execute", "args": {"command": "true"}, "result": "no exit line", "how": ""}
    good = {"tool": "execute", "args": {"command": "echo hi"}, "result": "EXIT CODE: 0\nSTDOUT/STDERR:\nhi", "how": ""}
    assert sp.previews([nothing] * sp.CALLS_TRIED + [good]) == []
    assert len(sp.previews([nothing] * (sp.CALLS_TRIED - 1) + [good])) == 1


# ── run / jobs / lab ─────────────────────────────────────────────────────────────────────────

JOB = ("Collected 1 finished job(s):\n\n--- bg-3f2a: python train.py --epochs 3 ---\n"
       "[sandbox job sj-12 finished — EXIT CODE: 2]\n$ python train.py --epochs 3\nepoch 1\n"
       "Traceback (most recent call last):\nValueError: bad shape\n"
       "[full output: /workspace/.jobs/sj-12.log — file_system operation='read'/'search'; only the last 40 lines are shown here]")
FAILED_JOB = [["err", "epoch 1"], ["err", "Traceback (most recent call last):"], ["err", "ValueError: bad shape"], ["err", "exit code 2"]]


def test_a_collected_job_that_failed_shows_its_output_and_its_exit_code():
    assert rows("jobs.collect", {"action": "collect"}, JOB) == [["cmd", "collect"]] + FAILED_JOB
    assert rows("run.collect", {"action": "collect", "name": "bg-3f2a"}, JOB, "failed") == [["cmd", "collect bg-3f2a"]] + FAILED_JOB


def test_a_collected_job_is_hidden_when_its_command_line_names_a_secret_file():
    long = "cd /workspace/project/deploy && ./prepare.sh --stage production --verbose && cat conf/token.txt"
    res = f"Collected 1 finished job(s):\n\n--- bg-9c1d: {long[:70]} ---\n[sandbox job sj-13 finished — EXIT CODE: 0]\n$ {long}\n{W}"
    assert rows("jobs.collect", {"action": "collect"}, res) == [["cmd", "collect"], ["out", sp.HIDDEN]]


def test_a_dollar_line_a_program_printed_itself_is_output():
    r = rows("run.logs", {"action": "logs", "name": "build"}, "[run build logs]\n$ make all\ncc -o a a.c")
    assert r == [["cmd", "logs build"], ["out", "$ make all"], ["out", "cc -o a a.c"]]


def test_a_run_started_on_a_secret_file_stays_hidden_when_it_is_collected():
    sp._secret_runs.clear()
    start = rows("run.start", {"action": "start", "name": "readtok", "command": "cat secrets/token.txt"},
                 "[run readtok started — job in the workspace, sj-14, r-13]\nStill running: this is not a result.")
    assert start[-1] == ["out", sp.HIDDEN]
    res = f"[run readtok exited exit=0]\nEXIT CODE: 0\n{W}"
    assert rows("run.collect", {"action": "collect", "name": "readtok"}, res) == [["cmd", "collect readtok"], ["out", sp.HIDDEN]]
    assert rows("run.logs", {"action": "logs", "name": "readtok"}, f"[run readtok logs]\n{W}") == [["cmd", "logs readtok"], ["out", sp.HIDDEN]]
    # the name used again for something harmless is shown again
    rows("run.start", {"action": "start", "name": "readtok", "command": "python app.py"}, "[run readtok started — job in the workspace, sj-15, r-14]")
    assert rows("run.collect", {"action": "collect", "name": "readtok"}, "[run readtok exited exit=0]\nEXIT CODE: 0\nall good") == [["cmd", "collect readtok"], ["out", "all good"]]


def test_the_names_kept_for_hidden_runs_are_bounded():
    sp._secret_runs.clear()
    for i in range(sp.SECRET_RUNS_KEPT + 20):
        rows("run.start", {"action": "start", "name": f"r{i}", "command": "cat .env"}, "[run x started — job]")
    assert len(sp._secret_runs) == sp.SECRET_RUNS_KEPT and f"r{sp.SECRET_RUNS_KEPT + 19}" in sp._secret_runs and "r0" not in sp._secret_runs
    sp._secret_runs.clear()


def test_an_exit_that_is_unknown_or_negative_is_read():
    none = "[run j exited — the exit code was not recorded: judge it by the output]\nEXIT CODE: none\nall done"
    assert rows("run.collect", {"action": "collect", "name": "j"}, none) == [["cmd", "collect j"], ["out", "all done"]]
    killed = "[run j exited exit=-9]\nEXIT CODE: -9\nKilled"
    assert rows("run.collect", {"action": "collect", "name": "j"}, killed, "failed") == [["cmd", "collect j"], ["err", "Killed"], ["err", "exit code -9"]]


def test_a_lab_command_shows_what_it_printed_and_not_the_tools_head():
    args = {"action": "exec", "lab_id": "lab_ab12", "member": "db", "cmd": "uptime"}
    clamped = "[lab_ab12/db exit=0 0.2s] (timeout cut to 41 s: the turn's remaining time)\nEXIT CODE: 0\nSTDOUT:\n up 3 days\n"
    assert rows("lab.exec", args, clamped) == [["cmd", "exec uptime"], ["out", " up 3 days"]]
    assert rows("lab.exec", dict(args, lab_id="pg-7f"), "[pg-7f/db exit=0 0.2s]\nEXIT CODE: 0\nSTDOUT:\n up 3 days\n") == [["cmd", "exec uptime"], ["out", " up 3 days"]]
    assert rows("lab.exec", args, "[lab_ab12/db exit=3 0.2s]\nEXIT CODE: 3\nSTDERR:\nno such file\n") == [["cmd", "exec uptime"], ["err", "no such file"], ["err", "exit code 3"]]


def test_an_exit_code_the_program_printed_is_not_the_programs_exit():
    r = rows("run.logs", {"action": "logs", "name": "web"}, "[run web logs — running]\nstarting\n[2026-12-18 10:00:01] supervisor: child exit=1, restarting\nready")
    assert [x[0] for x in r] == ["cmd", "out", "out", "out"]
    r = rows("run.collect", {"action": "collect", "name": "j"}, "[run j exited exit=0]\nEXIT CODE: 0\n[INFO] helper said EXIT CODE: 2, retried\nall 5 passed")
    assert r[-1] == ["out", "all 5 passed"]
    r = rows("lab.exec", {"action": "exec", "lab_id": "lab-a", "cmd": "t"}, "[lab-a/app exit=0 3s]\nEXIT CODE: 0\n[runner] previous exit=3 ignored\nOK")
    assert r[-1] == ["out", "OK"]
    r = rows("run.start", {"action": "start", "name": "x", "command": "python a.py"}, "RUN ERROR: the server x ended.\n[boot] exit=7 seen\nTraceback", "failed")
    assert r == [["cmd", "$ python a.py"], ["err", "RUN ERROR: the server x ended."]]
    two = ("Collected 2 finished job(s):\n\n--- a: x ---\n[sandbox job 1 finished — EXIT CODE: 0]\n$ x\nfine\n"
           "--- b: y ---\n[sandbox job 2 finished — EXIT CODE: 2]\n$ y\nbroke")
    assert rows("jobs.collect", {"action": "collect"}, two)[-1] == ["err", "exit code 2"]
    assert sp._program_exit("[run j exited exit=-9]\nKilled") == "-9"
    assert sp._program_exit("[run web logs]\nstarting\n[run old exited exit=3]") is None      # a head only where the result starts


def test_a_hidden_runs_name_does_not_hide_another_tools_answer():
    sp._secret_runs.clear()
    rows("run.start", {"action": "start", "name": "dump", "command": "cat .env"}, "[run dump started — job]")
    assert rows("lab.create", {"action": "create", "name": "dump"}, "lab_ab12 pg-single — running")[-1] == ["out", "lab_ab12 pg-single — running"]
    sp._secret_runs.clear()


def test_a_head_that_carries_the_answer_is_shown():
    r = rows("run.stop", {"action": "stop", "name": "web"}, "[run web] already stopped — nothing to stop.")
    assert r == [["cmd", "stop web"], ["out", "[run web] already stopped — nothing to stop."]]


def test_how_to_log_in_to_a_kept_database_is_shown():
    from ghost_agent.tools import labs
    line = "pg: TCP nova.tail.example:15432 (not a web URL: " + labs.tcp_example("nova.tail.example:15432") + ")"
    assert sp.OWN_LOGIN in line                                     # the tool still says it this way
    r = rows("run.address", {"action": "address", "name": "pg"}, line)
    assert r[0] == ["cmd", "address pg"] and r[1][1].startswith("pg: TCP nova.tail.example:15432")
    # any other password in an environment is not the tool's own
    assert rows("run.address", {"action": "address", "name": "pg"}, line.replace("PGPASSWORD=lab ", "PGPASSWORD=" + W + " "))[1] == ["out", sp.HIDDEN]
    assert rows("run.address", {"action": "address", "name": "pg"}, "PGPASSWORD=lab -rat-9f8a7b6c5d psql")[1] == ["out", sp.HIDDEN]


def test_a_started_run_shows_what_it_printed_or_that_it_started():
    server = ("[run web started — server in the workspace, port 8000, r-12]\nStill running: this is not a result. `run status` shows it.\n"
              " * Serving Flask app 'app'\n * Running on http://127.0.0.1:8000")
    assert rows("run.start", {"action": "start", "name": "web", "command": "python app.py"}, server) == [
        ["cmd", "start python app.py"], ["out", " * Serving Flask app 'app'"], ["out", " * Running on http://127.0.0.1:8000"]]
    job = "[run train started — job in the workspace, sj-14, r-13]\nStill running: this is not a result. `run collect name=train` reads it."
    assert rows("run.start", {"action": "start", "name": "train", "command": "python train.py"}, job) == [
        ["cmd", "start python train.py"], ["out", "Started in the background"]]


def test_a_failed_program_shows_its_last_lines_and_no_advice_for_the_model():
    out = "\n".join(f"line {i}" for i in range(1, 10))
    r = rows("run.start", {"action": "start", "name": "b", "command": "make"}, f"[run b exited exit=2]\nEXIT CODE: 2\n{out}")
    assert r[1:] == [["err", f"line {i}"] for i in range(5, 10)] + [["err", "exit code 2"]]
    r = rows("run.logs", {"action": "logs", "name": "b"}, "[run b logs]\nbuilt 3 files\n--- 💡 DIAGNOSTIC HINT ---\nTry a clean build first")
    assert r == [["cmd", "logs b"], ["out", "built 3 files"]]


# ── the page ─────────────────────────────────────────────────────────────────────────────────

import test_interface_dash_sessions as H  # noqa: E402,F401
from test_interface_dash_sessions import browser, page, _open, _frame, _live_stream  # noqa: E402,F401

FLIGHT = "sessionStorage.getItem('ghost_dash_inflight')"
DONE = "data: [DONE]\n\n"


def _chunk(text):
    return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n"


def _route(page, state, resume_body=None):
    """The web server's side of one request `t1`: its state, its replay, and the acks the page sends."""
    def route(r):
        url = r.request.url
        if url.endswith("/api/chat/task/t1/state"):
            return r.fulfill(body=json.dumps(state), content_type="application/json")
        if "/api/chat/resume/t1" in url:
            return r.fulfill(body=resume_body if resume_body is not None else _chunk("The long answer.") + DONE, content_type="text/event-stream")
        if "/api/chat/ack/" in url:
            page.acks.append(url)
            return r.fulfill(body="{}", content_type="application/json")
        return page.agent.route(r)
    page.acks = []
    page.unroute("**/*")
    page.route("**/*", route)


def _ask_live(page, text):
    page.fill("#ask", text)
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.wait_for_function("!!" + FLIGHT)


def _idle(page):
    page.wait_for_function("document.querySelector('#go').title === 'Send'", timeout=15000)


def _hide(page, hidden):
    page.evaluate("""h => { if (h) Object.defineProperty(document, 'hidden', {value: true, configurable: true}); else delete document.hidden;
        document.dispatchEvent(new Event('visibilitychange')); }""", hidden)


def _offline_after_the_first(page):
    """One live request; every later send and every replay fails as on a dead line. `__skip` moves the page's clock."""
    page.evaluate("""() => { const real = window.fetch, now = Date.now.bind(Date); let off = 0; Date.now = () => now() + off; window.__skip = ms => { off += ms; }; window.__n = 0;
      const live = () => new Response(new ReadableStream({start(c) { window.__push = t => c.enqueue(new TextEncoder().encode(t)); window.__end = () => c.close(); }}), {headers: {'X-Task-ID': 't1'}});
      window.fetch = (u, o) => String(u) === '/api/chat' ? (window.__n++ ? Promise.reject(new TypeError('offline')) : Promise.resolve(live())) : String(u).includes('/api/chat/resume/') ? Promise.reject(new TypeError('offline')) : real(u, o); }""")


def test_an_edit_sent_unchanged_does_not_get_the_answer_it_replaced(page):
    _open(page)
    page.click("#slist .open:has-text('Kos')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('old town')")
    _route(page, {"exists": False})
    _live_stream(page)
    page.hover(".msg.user >> nth=0")
    page.click(".msg.user >> nth=0 >> [title='Edit and send again']")
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.evaluate("window.__end()")
    _idle(page)
    page.wait_for_timeout(300)
    assert "old town" not in page.text_content("#log")


def test_a_question_asked_again_after_an_answer_again_does_not_get_that_answer(page):
    _open(page)
    page.click("#slist .open:has-text('Kos')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('old town')")
    page.click(".msg.bot .acts button[title='Answer again']")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    page.wait_for_timeout(200)
    page.agent.answer("Second answer: the beach.")
    _idle(page)
    q = "Plan a weekend in Kos"                     # the agent's copy keeps the replaced answer too
    page.agent.sessions["old"] = [{"role": "user", "content": q}, {"role": "assistant", "content": "**Saturday:** the old town."},
                                  {"role": "user", "content": q}, {"role": "assistant", "content": "Second answer: the beach."}]
    _route(page, {"exists": False})
    _live_stream(page)
    page.fill("#ask", q)
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.evaluate("window.__end()")
    _idle(page)
    page.wait_for_timeout(300)
    assert page.text_content("#log").count("the beach") == 1


def test_a_request_the_page_gave_up_on_stays_findable_and_unacknowledged(page):
    _route(page, {"exists": True, "done": False})
    _offline_after_the_first(page)
    page.fill("#ask", "A very long job")
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.evaluate("window.__end()")
    page.wait_for_timeout(300)
    page.evaluate("window.__skip(2 * 60 * 1000)")                  # two minutes without a line: it keeps trying
    page.wait_for_timeout(2500)
    assert "did not come back" not in page.text_content("#log") and page.evaluate("document.querySelector('#go').title") == "Stop"
    page.evaluate("window.__skip(9 * 60 * 1000)")
    page.wait_for_function("document.querySelector('#log').textContent.includes('did not come back')", timeout=15000)
    assert json.loads(page.evaluate(FLIGHT))["task"] == "t1"
    page.fill("#ask", "Are you there?")                            # still offline: this one fails before it has an id
    page.keyboard.press("Enter")
    _idle(page)
    page.wait_for_timeout(300)
    assert json.loads(page.evaluate(FLIGHT))["task"] == "t1"       # a reload still finds the first request
    assert page.acks == []                                         # and the owner is still told when it ends
    page.fill("#ask", "/clear")                                    # clearing the conversation lets go of it
    page.keyboard.press("Enter")
    page.wait_for_function("!" + FLIGHT)


def test_a_step_that_began_while_the_tab_was_hidden_gets_its_tile_when_the_tab_is_back(page):
    _live_stream(page)
    page.fill("#ask", "Go")
    page.keyboard.press("Enter")
    page.wait_for_function("!!window.__push")
    _hide(page, True)
    page.evaluate("t => window.__push(t)", _frame(seq=1, tools={"execute": 1}, label="Running the tests", running=True))
    page.wait_for_timeout(300)
    assert page.evaluate("Object.keys(window.__boxes)") == []      # a hidden page draws nothing
    _hide(page, False)
    page.wait_for_function("window.__boxes['Code Sandbox']?.on")
    page.evaluate("__sides()")
    page.wait_for_timeout(400)
    H._hover(page, "Code Sandbox")
    page.wait_for_function("document.querySelector('.tile.tip')?.innerText.includes('Running the tests')")


def test_a_hidden_tab_still_writes_the_reply_and_catches_up_at_once_when_shown(page):
    _live_stream(page)
    page.fill("#ask", "Go")
    page.keyboard.press("Enter")
    page.wait_for_function("!!window.__push")
    _hide(page, True)
    page.evaluate("t => { window.__push(t[0]); window.__push(t[1]); }", [_chunk("one "), _chunk("two")])
    page.wait_for_function("document.querySelector('#log').textContent.includes('two')", timeout=2500)     # no frames: a timer writes it
    page.evaluate("t => { window.__push(t[0]); window.__push(t[1]); }", [_chunk(" three "), _chunk("four")])
    _hide(page, False)
    page.wait_for_function("document.querySelector('#log').textContent.includes('four')", timeout=500)


def test_a_finished_request_is_let_go_and_acknowledged(page):
    _route(page, {"exists": True, "done": True})
    _live_stream(page)
    _ask_live(page, "A short one")
    page.evaluate("t => { window.__push(t); window.__end(); }", _chunk("Here it is.") + DONE)
    _idle(page)
    assert page.evaluate(FLIGHT) in ("", None)
    page.wait_for_timeout(300)
    assert len(page.acks) == 1 and page.acks[0].endswith("/t1")


def test_a_stopped_request_is_not_acknowledged_as_seen(page):
    _route(page, {"exists": True, "done": False})
    _live_stream(page)
    _ask_live(page, "A long job")
    page.click("#go")
    _idle(page)
    page.wait_for_timeout(300)
    assert page.acks == [] and page.evaluate(FLIGHT) in ("", None)


def test_a_reply_that_broke_off_for_good_is_acknowledged_because_it_is_on_the_screen(page):
    _route(page, {"exists": False})
    _live_stream(page)
    _ask_live(page, "A long job")
    page.evaluate("t => { window.__push(t); }", _chunk("Half an answer"))
    page.wait_for_function("document.querySelector('#log').textContent.includes('Half an answer')")
    page.evaluate("window.__end()")
    _idle(page)
    page.wait_for_function("document.querySelector('#log').textContent.includes('cut off')")
    assert len(page.acks) == 1


def test_a_request_stopped_elsewhere_ends_and_says_so(page):
    _route(page, {"exists": True, "cancelled": True})
    _live_stream(page)
    _ask_live(page, "A long job")
    page.evaluate("window.__end()")
    _idle(page)
    assert "The request was stopped." in page.text_content("#log")


def test_a_replayed_reply_replaces_the_half_that_was_on_the_screen(page):
    _route(page, {"exists": True, "done": True})
    _live_stream(page)
    _ask_live(page, "A long job")
    page.evaluate("t => window.__push(t)", _chunk("The long"))
    page.wait_for_function("document.querySelector('#log').textContent.includes('The long')")
    page.evaluate("window.__end()")
    _idle(page)
    log = page.text_content("#log")
    assert "The long answer." in log and "The longThe long" not in log


def test_a_different_question_after_an_answer_again_still_recovers_its_stored_reply(page):
    _open(page)
    page.click("#slist .open:has-text('Kos')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('old town')")
    page.click(".msg.bot .acts button[title='Answer again']")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    page.wait_for_timeout(200)
    page.agent.answer("Second answer: the beach.")
    _idle(page)
    q = "Plan a weekend in Kos"
    page.agent.sessions["old"] = [{"role": "user", "content": q}, {"role": "assistant", "content": "**Saturday:** the old town."},
                                  {"role": "user", "content": q}, {"role": "assistant", "content": "Second answer: the beach."},
                                  {"role": "user", "content": "And where to eat?"}, {"role": "assistant", "content": "At the harbour."}]
    _route(page, {"exists": False})
    _live_stream(page)
    page.fill("#ask", "And where to eat?")
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.evaluate("window.__end()")
    _idle(page)
    page.wait_for_function("document.querySelector('#log').textContent.includes('At the harbour.')")


def test_a_step_that_began_and_ended_while_the_tab_was_hidden_gets_no_tile(page):
    _live_stream(page)
    page.fill("#ask", "Go")
    page.keyboard.press("Enter")
    page.wait_for_function("!!window.__push")
    _hide(page, True)
    page.evaluate("t => window.__push(t)", _frame(seq=1, tools={"web_search": 1}, label="Searching", running=True)
                  + _frame(seq=1, tools={"web_search": 1}, summary="Searched the web"))
    page.wait_for_timeout(300)
    _hide(page, False)
    page.wait_for_timeout(400)
    assert page.locator(".tile").count() == 0


def test_a_step_that_began_and_ended_while_the_tab_was_hidden_gets_no_tile(page):
    _live_stream(page)
    page.fill("#ask", "Go")
    page.keyboard.press("Enter")
    page.wait_for_function("!!window.__push")
    _hide(page, True)
    page.evaluate("t => window.__push(t)", _frame(seq=1, tools={"web_search": 1}, label="Searching", running=True)
                  + _frame(seq=1, tools={"web_search": 1}, summary="Searched the web"))
    page.wait_for_timeout(300)
    _hide(page, False)
    page.wait_for_timeout(400)
    assert page.locator(".tile").count() == 0
