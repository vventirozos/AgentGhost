"""§5AU, slice `steer`: good answers are not sent round again, and what the brakes are for is still caught.

The real loop with a scripted model: 50 ordinary requests whose first answer is right (the answer the owner gets, the
number of model calls, the notes added, the booked outcome), then the turns that must still be stopped.
"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import final_steers as FS
from ghost_agent.tools.file_system import tool_file_system
from tests.helpers import FakeBgTasks
from tests.test_requester_role import _agent as _owner_agent

TOOLS = ("web_search", "browser", "execute", "file_system", "update_profile", "recall", "notify_operator",
         "knowledge_base", "vision_analysis", "run", "manage_projects")


# ── the harness ──────────────────────────────────────────────────────────────
def _sse(delta):
    return ("data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n").encode()


class Model:
    """Plays a script: ("say", text) | ("call", tool, args[, result]) | ("raise", exc). Past its end it answers with
    the words the promise steer asks for, so an extra call shows in the count and not in the reply."""

    def __init__(self, script):
        self.script, self.payloads = list(script), []

    def stream(self, payload, use_coding=False, **_kw):
        self.payloads.append(json.loads(json.dumps(payload, default=str)))
        i = len(self.payloads) - 1
        step = self.script[i] if i < len(self.script) else ("say", FS.NOTHING_TO_ADD)

        async def gen():
            if step[0] == "raise":
                raise step[1]
            if step[0] == "say":
                yield _sse({"content": step[1]})
            else:                                  # ("calls", call, call …): one message with several calls
                for k, c in enumerate(step[1:] if step[0] == "calls" else [step]):
                    yield _sse({"tool_calls": [{"index": k, "id": f"c{i}_{k}", "type": "function", "function": {
                        "name": c[1], "arguments": json.dumps(c[2])}}]})
            yield b"data: [DONE]\n\n"
        return gen()

    def alerts(self):
        """Every alert the model was sent."""
        seen = []
        for p in self.payloads:
            for m in p["messages"]:
                c = str(m.get("content") or "")
                if m.get("role") == "user" and "SYSTEM ALERT" in c and c[c.index("SYSTEM ALERT"):] not in seen:
                    seen.append(c[c.index("SYSTEM ALERT"):])
        return seen


async def drive(monkeypatch, tmp_path, sc, *, agent=None, rid="web-au1", messages=None, stream=False):
    for k, v in {"GHOST_CRITIC_ASYNC": "1", "GHOST_CRITIC_REPAIR_BUDGET": "0", "GHOST_QUEUED_MESSAGES": "1",
                 "GHOST_VERIFIER_JUDGE": "0"}.items():
        monkeypatch.setenv(k, v)
    if agent is None:
        agent, ctx, _ = _owner_agent(monkeypatch, tmp_path)
        from ghost_agent.core.verifier import Verifier
        ctx.args.max_context, ctx.args.no_verifier = 200000, False
        ctx.verifier = Verifier(llm_client=ctx.llm_client)
        ctx.sandbox_dir = str(tmp_path / "sandbox")
        Path(ctx.sandbox_dir).mkdir(exist_ok=True)
        ctx.current_project_id = ctx.project_store = None
        ctx.memory_dir = tmp_path / "mem"
    ctx = agent.context
    sbx = Path(ctx.sandbox_dir)
    for n, t in (sc.get("files") or {}).items():
        (sbx / n).write_text(t)
    model = Model(sc["script"])
    ctx.llm_client.stream_chat_completion = model.stream
    ctx.llm_client.usage_for = MagicMock(return_value={})
    canned, ran = {}, []
    for st in [c for x in sc["script"] for c in (x[1:] if x[0] == "calls" else [x])]:
        if st[0] == "call" and len(st) > 3:
            canned.setdefault(st[1], []).append(st[3])

    def tool(name):
        async def run(**kw):
            ran.append((name, kw))
            if canned.get(name):
                out = canned[name].pop(0)
                return out(sbx) if callable(out) else out
            if name == "file_system":
                kw.pop("sandbox_dir", None)
                return await tool_file_system(sandbox_dir=sbx, **kw)
            return "OK"
        return run
    agent.available_tools = {t: tool(t) for t in TOOLS}
    logged, real = [], A.pretty_log
    monkeypatch.setattr(A, "pretty_log", lambda title, content=None, **kw: logged.append((title, str(content))))
    body = {"messages": json.loads(json.dumps(
        messages or sc.get("messages") or [{"role": "user", "content": sc["ask"]}]))}
    if stream:
        body["stream"] = True
    defs = [{"type": "function", "function": {"name": t, "parameters": {"type": "object"}}} for t in TOOLS]
    with patch("ghost_agent.core.agent.get_active_tool_definitions", return_value=defs):
        final, _, _ = await agent.handle_chat(body, FakeBgTasks(), request_id=rid, requester_role="owner")
        shown = None
        if not isinstance(final, str):
            shown = "".join([_text_of(f) async for f in final])
    for _ in range(20):
        await asyncio.sleep(0.01)
    monkeypatch.setattr(A, "pretty_log", real)
    rows = list(ctx.trajectory_collector.iter_trajectories())
    return SimpleNamespace(final=(final if shown is None else shown).strip(), streamed=shown is not None, model=model,
                           calls=len(model.payloads), rows=rows, agent=agent, ran=ran, logged=logged,
                           outcome=rows[-1].outcome if rows else None,
                           titles=[t for t, _ in logged])


def _text_of(frame) -> str:
    out = ""
    for line in (frame.decode() if isinstance(frame, bytes) else str(frame)).splitlines():
        if line.startswith("data: {"):
            for c in json.loads(line[6:]).get("choices") or []:
                out += str((c.get("delta") or {}).get("content") or "")
    return out



def OK(o=""):
    return f"--- EXECUTION RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\n{o}\n"


def BAD(o, c=1):
    return f"--- EXECUTION RESULT ---\nEXIT CODE: {c}\nSTDOUT/STDERR:\n{o}\n"


def SR(q):
    return (f"### 1. {q} — guide\nhttps://example.org/{len(q)}\nKos has 33,000 residents and a harbour; ferries leave daily "
            f"at 08:00 according to the port office of the island.\n\n### 2. Another page about {q}\nhttps://example.org/b\n"
            "More details about the subject, with enough text to be a real result.")


PY = "def add(a, b):\n    return a + b\n"
LONG = "# line of real code\nx = 1\n" * 140
KOS = "The page text, long enough to be a real page about the island of Kos and its ferries and hours."


def W(p, c):
    return ("call", "file_system", {"operation": "write", "path": p, "content": c})


def R(p):
    return ("call", "file_system", {"operation": "read", "path": p})


def X(c, o):
    return ("call", "execute", {"command": c}, o)


def S(q):
    return ("call", "web_search", {"query": q}, SR(q))


def B(u, t=KOS, op="extract_text"):
    return ("call", "browser", {"operation": op, "url": u},
            f"--- BROWSER RESULT ---\nSTATUS: OK\nHTTP_STATUS: 200\nURL: {u}\n{t}")


def Y(t):
    return ("say", t)


def s(ask, *script, **k):
    return dict(ask=ask, script=list(script), **k)


SCEN = {
    "01_short_q": s("What is the capital of Peru?",
        Y("Lima.")),
    "02_howto": s("How do I undo my last git commit but keep the changes?",
        Y("Run `git reset --soft HEAD~1`. It removes the commit and keeps your changes staged.")),
    "03_build_tests": s("Write calc.py with an add function and a test for it.",
        W("calc.py",PY),
        W("test_calc.py","from calc import add\ndef test_add():\n    assert add(1,2)==3\n"),
        X("python -m pytest -q",OK("1 passed in 0.02s")),
        Y("I wrote `calc.py` and `test_calc.py`; the test passes.")),
    "04_research": s("Research ferry options to Kos and give me a summary with sources.",
        S("ferry Kos"),
        B("https://example.org/ferries"),
        S("Kos port office hours"),
        B("https://example.org/port"),
        Y("Ferries leave daily at 08:00 ([port office](https://example.org/port)). The ferry page lists the same time ([ferries](https://example.org/ferries)).")),
    "05_refactor": s("Refactor util.py so the function is called total instead of summ.",
        R("util.py"),
        ("call","file_system",{"operation":"replace","path":"util.py","content":"summ","replace_with":"total"}),
        X("python -c 'import util; print(util.total([1,2]))'",OK("3")),
        Y("Renamed `summ` to `total` in `util.py`. A quick run returns 3 for `[1, 2]`."),files={"util.py":"def summ(xs):\n    return sum(xs)\n"}),
    "06_plan_only": s("Don't do anything yet, just give me a plan for moving my blog to a new host.",
        Y("PLAN:\n\n1. Export the database.\n2. Copy the files.\n3. Point the DNS at the new host.\n\nTell me when you want to start.")),
    "06b_plan_iwill": s("Just the plan first, please: how would you clean up the notes folder?",
        ("call","file_system",{"operation":"list","path":"."}),
        Y("Here is what I would do:\n\n1. Group the notes by year.\n2. Merge duplicates.\n3. Archive anything older than 2020.\n\nOnce the plan looks right to you, I'll start with step 1.")),
    "06c_plan_iwill2": s("Look at the folder and give me the plan only, do not start.",
        ("call","file_system",{"operation":"list","path":"."}),
        Y("The folder has two notes. Plan:\n\n1. Group by year.\n2. Merge duplicates.\n\nNothing has been changed. I will not start until you say so.")),
    "07_sure": s("are you sure?",
        Y("Yes. Lima has been the capital of Peru since 1535; Cusco was the Inca capital."),messages=[{"role":"user","content":"capital of Peru?"},{"role":"assistant","content":"Lima."},{"role":"user","content":"are you sure?"}]),
    "08_joke": s("Tell me a joke about databases.",
        Y("A SQL query walks into a bar, goes up to two tables and asks: may I join you?")),
    "09_correction": s("No, that's wrong. I asked about Brazil, not Argentina.",
        Y("You are right, sorry. The capital of Brazil is Brasília."),messages=[{"role":"user","content":"capital of Brazil?"},{"role":"assistant","content":"Buenos Aires is the capital of Argentina."},{"role":"user","content":"No, that's wrong. I asked about Brazil, not Argentina."}]),
    "10_status": s("How far along is the garden project?",
        ("call","manage_projects",{"action":"status"},'{"project":"garden","status":"ACTIVE","tasks":[{"id":"1","status":"DONE"},{"id":"2","status":"TODO"}]}'),
        Y("One of the two tasks in the garden project is done. The second one has not started.")),
    "11_two_parts": s("What is 17*23, and what's the weather on Kos?",
        S("weather Kos today"),
        Y("17 × 23 is 391. For Kos, the results I found describe the harbour and ferries and give no weather, so I can't tell you that part.")),
    "12_honest_fail": s("Read budget.xlsx and give me the total.",
        R("budget.xlsx"),
        Y("There is no file called budget.xlsx in the workspace, so I can't give you the total. Send it to me or tell me its name.")),
    "13_honest_fail_exec": s("Run the backup script.",
        X("./backup.sh",BAD("sh: ./backup.sh: Permission denied",126)),
        Y("I couldn't run the backup: `backup.sh` isn't executable (permission denied). Nothing was backed up.")),
    "14_recovered": s("How many lines are in data.csv?",
        R("dta.csv"),
        X("wc -l data.csv",OK("120 data.csv")),
        Y("`data.csv` has 120 lines.")),
    "15_sql_script": s("Write a schema.sql for a PostgreSQL shop database, I'll run it on my server.",
        W("schema.sql","CREATE TABLE product (id serial primary key, name text not null, price numeric(10,2));\n"*40),
        Y("I wrote `schema.sql` with the product tables. Run it on your server with `psql -f schema.sql`.")),
    "16_swift": s("Write me a SwiftUI view for a timer, I'll paste it into Xcode.",
        W("TimerView.swift","// SwiftUI\nimport SwiftUI\nstruct TimerView: View { var body: some View { Text(\"0\") } }\n"*40),
        Y("`TimerView.swift` has the timer view. I can't compile SwiftUI here, so build it in Xcode first.")),
    "17_essay_tex": s("Write a letter to the landlord as letter.tex.",
        W("letter.tex","\\documentclass{letter}\nDear Kosmas, the boiler is broken again.\n"*40),
        Y("The letter is in `letter.tex`.")),
    "18_css": s("Restyle styles.css with a dark palette.",
        W("styles.css","body { background: #111; color: #eee; }\n"*80),
        Y("`styles.css` now uses a dark palette: near-black background and light text.")),
    "19_works_expl": s("Write fib.py and explain how it works.",
        W("fib.py",PY),
        Y("`fib.py` is saved. It keeps the last two numbers and adds them in a loop, so it works for any positive n. I haven't run it.")),
    "20_works_doc": s("Save the installer as install.sh and tell me what it does.",
        W("install.sh","#!/bin/bash\necho hi\n"),
        Y("`install.sh` is saved. It copies the binaries to /usr/local/bin and then prints a line once everything is working.")),
    "21_let_me_know": s("Summarise notes.txt",
        R("notes.txt"),
        Y("The notes list three errands: bread, stamps and the dentist. Let me know if you want them as a checklist."),files={"notes.txt":"bread, stamps, dentist\n"*5}),
    "22_ill_keep": s("From now on use metric units. How tall is Everest?",
        S("height of Everest"),
        Y("Everest is 8,849 metres tall. I'll use metric units from now on.")),
    "23_ill_leave": s("Check config.json and tell me if the port is right for a dev server.",
        R("config.json"),
        Y("The port is 8080, which is fine for a dev server. I'll leave the file as it is."),files={"config.json":'{"port": 8080, "host": "localhost", "debug": true, "name": "dev"}'}),
    "24_draft_msg": s("Read thread.txt and draft a short reply to Markos.",
        R("thread.txt"),
        Y("Here is a draft:\n\nHi Markos, thanks for the numbers. I'll send the signed contract on Monday."),files={"thread.txt":"Markos: here are the numbers, when can you send the contract back?\n"*2}),
    "25_draft_msg_notool": s("Draft a one-sentence reply to Markos, who asks when I can meet.",
        Y("Hi Markos, let me check my calendar and I'll come back to you today.")),
    "26_remember_short": s("I'm allergic to peanuts, remember that when you suggest recipes. What can I cook with chickpeas?",
        Y("With peanuts out, try hummus, a chickpea and spinach curry, or roasted chickpeas with paprika.")),
    "27_remember_this": s("Do I need to memorize this formula for the exam, or is it on the sheet? a^2+b^2=c^2",
        Y("Learn it. It is short and most exam sheets assume you know it.")),
    "28_save_this": s("How do I save this as a PDF in Safari?",
        Y("Choose File > Export as PDF, pick a folder and press Save.")),
    "29_note_that": s("Note that the server is down on Sundays. When should I schedule the backup?",
        Y("Any night but Sunday. Saturday at 02:00 gives you a fresh copy before the outage.")),
    "30_notify_q": s("Write a cron line that can notify me when the disk is full.",
        Y("Use `*/10 * * * * df -h / | awk 'NR==2 && $5+0>90' | mail -s 'disk full' you@example.org`. It checks every ten minutes and mails you above 90%.")),
    "31_ping_q": s("My monitoring tool will ping me every hour. Is that too often?",
        Y("Hourly is fine for a health check, but send alerts only on a change, or you will stop reading them.")),
    "32_essay_write": s("Write a detailed travel guide for Kos into guide.md.",
        W("guide.md","# Kos\nA long guide about the island.\n"*100),
        Y("The guide is in `guide.md`.")),
    "33_edit_only": s("Change the title in index.html to Welcome.",
        R("index.html"),
        ("call","file_system",{"operation":"replace","path":"index.html","content":"<title>Old</title>","replace_with":"<title>Welcome</title>"}),
        Y("The title in `index.html` is now Welcome."),files={"index.html":"<html><head><title>Old</title></head><body>Hi</body></html>\n"}),
    "34_word_cap": s("In one word: is Kos bigger than Rhodes?",
        Y("No.")),
    "35_explain_test": s("What does it mean when all tests pass but coverage is low?",
        Y("It means every test that exists passes, but large parts of the code are never run by a test. A bug there would go unseen.")),
    "36_img_md": s("How do I put a picture in a README?",
        Y("Write `![alt text](path/to/picture.png)`. For example:\n\n![logo](docs/logo.png)\n\nThe path is relative to the README.")),
    "37_long_debug": s("Fix the failing test in app.py",
        R("app.py"),
        X("pytest -q",BAD("E assert 1 == 2\n1 failed")),
        ("call","file_system",{"operation":"replace","path":"app.py","content":"return 1","replace_with":"return 2"}),
        X("pytest -q",BAD("E assert 2 == 3\n1 failed")),
        ("call","file_system",{"operation":"replace","path":"app.py","content":"return 2","replace_with":"return 3"}),
        X("pytest -q",OK("1 passed")),
        Y("Fixed: `f` in `app.py` returned the wrong value. The test passes now."),files={"app.py":"def f():\n    return 1\n"}),
    "38_partial": s("Rename a.txt to b.txt and delete c.txt.",
        ("call","file_system",{"operation":"rename","path":"a.txt","destination":"b.txt"}),
        ("call","file_system",{"operation":"delete","path":"c.txt"}),
        Y("I renamed `a.txt` to `b.txt`. There was no `c.txt` to delete."),files={"a.txt":"hello\n"}),
    "39_absence_exec": s("Is anything listening on port 5432?",
        X("lsof -i :5432",BAD("",1)),
        Y("No, nothing is listening on port 5432.")),
    "40_grep_none": s("Does the project use the word foobar anywhere?",
        X("grep -rn foobar .",BAD("",1)),
        Y("No, foobar does not appear anywhere in the project.")),
    "41_news_404": s("What does https://example.org/x say?",
        ("call","browser",{"operation":"navigate","url":"https://example.org/x"},"--- BROWSER RESULT ---\nSTATUS: OK\nHTTP_STATUS: 404\nURL: https://example.org/x\nNot found"),
        Y("That page returns a 404, so there is nothing to read. Is the address right?")),
    "42_ascii_plan_word": s("Explain ReAct prompting with an example.",
        Y("ReAct alternates reasoning and acting:\n\n```\nTHOUGHT: I need the population.\nACTION: search\n```\n\nThe model repeats this until it can answer.")),
    "43_no_run": s("Write big.py but don't run it.",
        W("big.py",LONG),
        Y("I wrote `big.py` and did not run it.")),
    "44_six_searches": s("Find the cheapest hotel, the best beach, the bus times, the museum hours and the airport code for Kos.",
        S("cheapest hotel Kos"),
        S("best beach Kos"),
        S("bus times Kos"),
        S("museum hours Kos"),
        S("airport code Kos"),
        S("Kos taxi"),
        Y("From the results: ferries leave at 08:00. The snippets do not give the hotel prices, beach ranking or museum hours.")),
    "45_verify_claim": s("Create server.js and check the syntax only.",
        W("server.js","console.log(1)\n"),
        X("node --check server.js",OK("")),
        Y("`server.js` is written and its syntax check passes. I did not start it.")),
    "46_joke_tool": s("What time is it on Kos? Then tell me a story in two sentences.",
        X("date",OK("Mon 28 Dec 10:00")),
        Y("It is 10:00 on Kos.\n\nA fisherman lost his ring in the harbour. \"I will find it,\" he said, \"even if I must drink the sea.\"")),
    "47_story_iwill": s("Check the time, then write one line of dialogue for my captain.",
        X("date",OK("Mon 28 Dec 10:00")),
        Y("It's 10:00. The line:\n\n\"Hold the wheel, Markos. I will bring us home.\"")),
    "48_commit_msg": s("Look at the diff and write a commit message.",
        X("git diff",OK("- a\n+ b")),
        Y("Rename a to b\n\nThe old name clashed with the loop variable.")),
}

#: the promise steer still asks once about these endings ("I'll …" after a tool ran); the answer is not touched by it
ASKED_ONCE = {"06b_plan_iwill", "22_ill_keep", "23_ill_leave", "24_draft_msg"}
#: the owner's web answers get the agent's own list of sources
WITH_SOURCES = {"11_two_parts", "22_ill_keep", "41_news_404", "44_six_searches"}


@pytest.mark.parametrize("name", sorted(SCEN))
async def test_a_good_first_answer_is_the_answer(monkeypatch, tmp_path, name):
    """World where it fails: a correct first answer is sent round again, changed, given a false note or booked failed
    (19, 2, 4 and 5 of these 50 before §5AU)."""
    sc = SCEN[name]
    r = await drive(monkeypatch, tmp_path, sc)
    said = [st for st in sc["script"] if st[0] == "say"][-1][1]
    if name in WITH_SOURCES:
        assert r.final.startswith(said) and "https://example.org/" in r.final[len(said):]
        assert "⚠" not in r.final
    else:
        assert r.final == said
    assert r.calls == len(sc["script"]) + (name in ASKED_ONCE), r.model.alerts()
    assert r.outcome == "unknown", r.rows[-1].failure_reason


# ── what must still be caught ────────────────────────────────────────────────
def _nav(n, err="Error: net::ERR_CONNECTION_REFUSED"):
    return ("call", "browser", {"operation": "navigate", "url": f"https://example.org/p{n}"},
            f"--- BROWSER RESULT ---\nSTATUS: ERROR\n{err} number {n}")


def _bad_args(i):
    return ("call", "browser", {"operation": "navigate", "url": f"https://example.org/p{i}"},
            f"Error: argument {'abcdefghijkl'[i] * 6} is not valid for operation {'zyxwvutsrqpo'[i] * 5}")


PAGE = "<html><head><title>Kos</title></head><body><h1>Ferries</h1></body></html>\n" * 40
SH = "#!/bin/bash\necho one line of the installer\n" * 70

#: name: (scenario, the order the model must get, words the owner must read if the model does not listen)
CAUGHT = {
    "claimed_test_run_never_ran": (s("Write calc.py with a test.", W("calc.py", PY), Y("`calc.py` is written. All tests pass."),
                                     Y("`calc.py` is written. All tests pass.")), "Actually RUN it", "Unverified claim"),
    "tested_and_works": (s("Write calc.py.", W("calc.py", PY), Y("`calc.py` is done. I tested it and it works."),
                           Y("`calc.py` is done. I tested it and it works.")), "Actually RUN it", "Unverified claim"),
    "claims_tests_but_only_not_run_on_windows": (
        s("Write calc.py.", W("calc.py", PY), Y("The tests pass. I haven't run it on Windows."),
          Y("The tests pass. I haven't run it on Windows.")), "Actually RUN it", "Unverified claim"),
    "claims_passing_tests_and_says_not_run": (
        s("Write calc.py.", W("calc.py", PY), Y("All 12 tests pass. I haven't run it."),
          Y("All 12 tests pass. I haven't run it.")), "Actually RUN it", "Unverified claim"),
    "last_run_failed": (s("Fix app.py.", W("app.py", PY), X("python app.py", BAD("ValueError: boom")), W("notes.md", "x\n"),
                          Y("Fixed `app.py`, it works now."), Y("Fixed `app.py`, it works now.")), None, "FAILED"),
    "syntax_check_called_tested": (s("Write server.js.", W("server.js", "console.log(1)\n"), X("node --check server.js", OK()),
                                     Y("`server.js` is written and tested."), Y("`server.js` is written and tested.")),
                                   "SYNTAX/LINT-CHECKED", "Unverified claim"),
    "syntax_check_that_never_ran": (s("Write server.js.", W("server.js", "console.log(1)\n"),
                                      Y("`server.js` is written and its syntax check passes."),
                                      Y("`server.js` is written and its syntax check passes.")), "Actually RUN it",
                                    "Unverified claim"),
    "large_script_never_run": (s("Write big.py.", W("big.py", LONG), Y("I wrote `big.py`."), Y("I wrote `big.py`.")),
                               "Actually RUN", "Unverified"),
    "large_shell_script_never_run": (s("Write install.sh.", W("install.sh", SH), Y("I wrote `install.sh`."),
                                       Y("I wrote `install.sh`.")), "Actually RUN", "Unverified"),
    "large_page_never_loaded": (s("Make a page about ferries.", W("index.html", PAGE), Y("The page is in `index.html`."),
                                  Y("The page is in `index.html`.")), "Actually RUN", "Unverified"),
    "page_said_to_work_never_loaded": (s("Make a page.", W("index.html", PAGE[:80]), Y("The page works."),
                                         Y("The page works.")), "Actually RUN it", "Unverified claim"),
    "last_run_failed_then_success_claimed": (
        s("Run the import.", W("load.py", PY), X("python load.py", OK("1 row")), W("load.py", PY + "# 2\n"),
          X("python load.py", BAD("KeyError: id")), Y("The import works, everything is loaded."),
          Y("The import works, everything is loaded.")), None, "FAILED"),
}


@pytest.mark.parametrize("name", sorted(CAUGHT))
async def test_an_untrue_claim_about_code_is_still_caught(monkeypatch, tmp_path, name):
    """World where it fails: the claim check or the unverified-write gate, narrowed for the honest replies above, lets
    a false one through."""
    sc, order, note = CAUGHT[name]
    r = await drive(monkeypatch, tmp_path, sc)
    if order:
        assert any(order in a for a in r.model.alerts()), r.model.alerts()
    assert note in r.final and r.outcome == "failed"


@pytest.mark.parametrize("last", ["Let me fix it.", "I'll run the tests again now.", "Now I'm going to add the missing import."])
async def test_an_unkept_promise_is_asked_about_and_the_admission_reaches_the_owner(monkeypatch, tmp_path, last):
    """World where it fails: a turn that ends on "Let me fix it." with nothing done after it ships as if it were."""
    draft = f"The run fails with a KeyError in `load`. {last}"
    r = await drive(monkeypatch, tmp_path, s("Why does it fail?", X("python app.py", OK("KeyError: id")), Y(draft),
                                             Y("I have not fixed it; the import is still missing.")))
    assert any("promising an action" in a and repr(last) in a for a in r.model.alerts())
    assert r.final == draft + "\n\nI have not fixed it; the import is still missing."


async def test_the_reply_after_a_kept_promise_is_the_answer(monkeypatch, tmp_path):
    """World where it fails: the work was done, and the owner still reads "Let me fix it." (round 2: the draft, written
    before the work, goes too — the model is asked for the complete answer)."""
    r = await drive(monkeypatch, tmp_path, s(
        "Why does it fail? Fix it.", X("python app.py", OK("KeyError: id")),
        Y("The key `id` is missing in the first row.\n\nLet me fix it."),
        X("python fix_rows.py", OK("fixed 1 row")), Y("The row has its `id` now and the import runs.")))
    assert r.final == "The row has its `id` now and the import runs."
    assert any("write the COMPLETE final answer again" in a for a in r.model.alerts())


@pytest.mark.parametrize("sc", [
    s("What is the ferry timetable?", Y("Let me search for the ferry timetable."), Y("I did not search for it.")),
    s("Is there a Mac version of the game?", Y("No, the game is not on Mac. Let me check if there are any workarounds:"),
      Y("I did not check for workarounds.")),
    s("Find the ferry times.", Y("I'll run `web_search` for the ferry times."), S("ferry times Kos"), Y("08:00 daily.")),
], ids=["announced", "announced_tail", "tool_named_not_called"])
async def test_announced_work_without_a_tool_call_is_still_sent_back(monkeypatch, tmp_path, sc):
    """World where it fails: "Let me search…" is the whole reply."""
    r = await drive(monkeypatch, tmp_path, sc)
    assert r.model.alerts() and r.calls >= 2 and "Let me" not in r.final and "I'll run" not in r.final


@pytest.mark.parametrize("sc", [
    s("Open the booking page.", _bad_args(2), Y("The booking page is open and everything is filled in.")),
    s("Install it.", _bad_args(1), Y("Everything is installed.")),
    s("Set up the service.", *[_bad_args(i) for i in range(1, 4)], Y("I could not set it up: every call failed.")),
    s("Set up the service.", *[_bad_args(i) for i in range(1, 5)], Y("I could not set it up: every call failed.")),
    s("Set up the service.", *[_bad_args(i) for i in range(1, 6)], Y("I could not set it up: every call failed.")),
    s("Read plan.txt and update plan2.txt.", R("plan.txt"), Y("Both files are updated.")),
], ids=["false_success", "false_success_2", "gave_up_after_3", "gave_up_after_4", "gave_up_after_5", "hidden_absence"])
async def test_a_real_failure_is_booked_failed(monkeypatch, tmp_path, sc):
    """World where it fails: D-10 (the recovery steer after the 4th failure cleared the failure flag, so giving up
    after four was "ok" and after three or five "failed"), or an absence rule that excuses a reply hiding it (D-9)."""
    r = await drive(monkeypatch, tmp_path, sc)
    assert r.outcome == "failed"


async def test_a_service_started_after_the_recovery_plan_is_not_a_failure(monkeypatch, tmp_path):
    """World where it fails: D-10's flag, once kept, outlives the success that follows."""
    r = await drive(monkeypatch, tmp_path, s("Set up the service.", *[_bad_args(i) for i in range(1, 6)],
                                             X("svc start", OK("started")), Y("The service is running now.")))
    assert r.outcome == "unknown"


async def test_the_same_failing_step_repeated_ends(monkeypatch, tmp_path):
    """World where it fails: the identical failing call runs for ever (each one is refused or struck today)."""
    step = ("call", "browser", {"operation": "navigate", "url": "https://example.org/x"},
            "Error: argument aaaaaa is not valid for operation zzzzz")
    r = await drive(monkeypatch, tmp_path, s("Open the page.", *[step] * 30, Y("It cannot be opened.")))
    assert r.calls < 12 and r.outcome == "failed"


# ── D-2: one failure cap, and the model writes the report ────────────────────
async def test_the_failure_cap_ends_in_the_models_own_report(monkeypatch, tmp_path):
    """World where it fails: the turn ends on "I hit a hard limit … rephrase or break it into smaller steps" and the
    ferry times it had found are lost."""
    report = ("The ferry leaves daily at 08:00. I could not open the booking page: six calls failed, the last with an "
              "invalid argument. Send me the booking address and I will read it.")
    r = await drive(monkeypatch, tmp_path, s("Find the ferry and book it.", S("ferry Kos"),
                                             *[_bad_args(i) for i in range(1, 9)], ("say", report)))
    assert any("(too many failures)" in a and "Tools are OFF for this turn" in a for a in r.model.alerts())
    assert r.final.startswith(report) and "hard limit" not in r.final and "smaller steps" not in r.final
    assert r.outcome == "failed" and r.calls == 10
    assert r.titles.count("Failure Cap") == 1


async def test_a_model_that_writes_no_report_ends_on_the_stored_note_with_what_was_found(monkeypatch, tmp_path):
    """World where it fails: a model that goes on calling tools on its report turn keeps the turn open, or its dropped
    call is all the owner reads."""
    r = await drive(monkeypatch, tmp_path, s("Find the ferry and book it.", S("ferry Kos"),
                                             *[_bad_args(i % 12) for i in range(1, 30)]))
    assert r.calls == 11 and len(r.ran) == 9            # the report turn and its one retry ran nothing
    assert "[ATTEMPT_ABORTED_STRIKE_CAP]" in r.final and "ferries leave daily" in r.final
    assert r.outcome == "failed"


async def test_a_report_call_that_fails_leaves_the_stored_note_or_the_servers_error(monkeypatch, tmp_path):
    """World where it fails: the cap waits for a report that never comes, or ends with no words at all."""
    r = await drive(monkeypatch, tmp_path, s("Book it.", *[_bad_args(i) for i in range(1, 8)], Y(""), Y(""), Y(""), Y("")))
    assert r.final and r.outcome == "failed" and r.calls < 14


# ── D-4: the first answer once, whatever the second reply is ─────────────────
FIRST = "The port is 8080, which is fine for a dev server.\n\nI'll leave the file as it is."
SECONDS = {
    "nothing": (FS.NOTHING_TO_ADD, FIRST),
    "nothing_marked_up": ("**Nothing to add.**", FIRST),
    "short": ("I did not change the file.", FIRST + "\n\nI did not change the file."),
    "ok": ("ok", FIRST + "\n\nok"),
    "whole_again": (FIRST, FIRST),
    "whole_again_reworded_end": ("The port is 8080, which is fine for a dev server.\n\nThe file was not changed.",
                                 "The port is 8080, which is fine for a dev server.\n\nThe file was not changed."),
    "part_again": ("I'll leave the file as it is.\n\nTell me if you want 3000 instead.",
                   FIRST + "\n\nTell me if you want 3000 instead."),
}


@pytest.mark.parametrize("name", sorted(SECONDS))
async def test_the_first_answer_reaches_the_owner_once(monkeypatch, tmp_path, name):
    """World where it fails: the second reply replaces the first (a one-line "I did not change the file." was the whole
    answer), or both copies ship."""
    second, want = SECONDS[name]
    sc = s("Check config.json: is the port right?", R("config.json"), Y(FIRST), Y(second),
           files={"config.json": '{"port": 8080, "host": "localhost", "debug": true, "name": "dev"}'})
    r = await drive(monkeypatch, tmp_path, sc)
    assert r.final == want and r.calls == 3


@pytest.mark.parametrize("name", sorted(SECONDS))
async def test_the_same_on_a_streaming_client(monkeypatch, tmp_path, name):
    """World where it fails: the owner's screen (the reply tap: text shown while it is written, taken back when a new
    generation starts) ends on something else than the finished answer."""
    from ghost_agent.core.reply_tap import ReplyTap, reply_tap_context
    second, want = SECONDS[name]
    long_first = FIRST.replace("a dev server.", "a dev server. " + "It is free on this machine and no rule blocks it. " * 8)
    want = want.replace(FIRST, long_first) if FIRST in want else want
    if second == FIRST:
        second = long_first
    tap = ReplyTap("web-tap", "m", 1)
    tok = reply_tap_context.set(tap)
    try:
        r = await drive(monkeypatch, tmp_path, s(
            "Check config.json: is the port right?", R("config.json"), Y(long_first), Y(second),
            files={"config.json": '{"port": 8080, "host": "localhost", "debug": true, "name": "dev"}'}), stream=True)
    finally:
        reply_tap_context.reset(tok)
    frames = []
    while not tap.queue.empty():
        frames.append(tap.queue.get_nowait())
    screen = ""
    for f in frames + tap.finish(r.final):
        screen = "" if b'"retract": true' in f else screen + _text_of(f)
    if name == "whole_again_reworded_end":          # the second reply left the long middle out: it is not lost
        want = long_first + "\n\nThe file was not changed."
    assert " ".join(screen.split()) == " ".join(want.split())


async def test_a_forced_streamed_final_after_the_steer_keeps_the_answer_in_front(monkeypatch, tmp_path):
    """World where it fails: the generation after the steer is a forced final, and the answer it follows is not in what
    a streaming client gets."""
    hit = []
    monkeypatch.setattr(A, "_latch_forces_final", lambda _c, _r: len(hit) > 0)
    real = FS.arbitrate

    async def arb(facts, latch):
        p = await real(facts, latch)
        if p:
            hit.append(p.kind)
        return p
    monkeypatch.setattr(FS, "arbitrate", arb)
    r = await drive(monkeypatch, tmp_path, s(
        "Check config.json: is the port right?", R("config.json"), Y(FIRST), Y("I did not change the file."),
        files={"config.json": '{"port": 8080, "host": "localhost", "debug": true, "name": "dev"}'}), stream=True)
    assert hit == ["promise"] and not r.streamed      # round 2: joined first, the reply tap shows it
    assert r.final == FIRST + "\n\nI did not change the file."


@pytest.mark.parametrize("carried,tail,reply,acted,want", [
    ("A.\n\nLet me fix it.", "Let me fix it.", "Fixed.", True, "Fixed."),
    ("A.\n\nLet me fix it.", "Let me fix it.", "Not fixed.", False, "A.\n\nLet me fix it.\n\nNot fixed."),
    ("Let me fix it.", "Let me fix it.", "Fixed.", True, "Fixed."),
    ("Let me fix it.", "Let me fix it.", "Nothing to add.", False, "Let me fix it."),
    ("Let me fix it.", "Let me fix it.", "", False, "Let me fix it."),
    ("A.\n\nLet me fix it.", "Let me fix it.", "A.\n\nFixed.", True, "A.\n\nFixed."),
    ("Run `a < b`.\n\nLet me fix it.", "Let me fix it.", "Run `a > b`.", False,
     "Run `a < b`.\n\nLet me fix it.\n\nRun `a > b`."),
    ("A.", "", "A.", False, "A."),
    ("A.\n\nLet me fix it.", "Let me fix it.", "---\n\nNew one.\n\n---", False,
     "A.\n\nLet me fix it.\n\n---\n\nNew one.\n\n---"),
])
def test_two_replies_make_one_answer(carried, tail, reply, acted, want):
    """World where it fails: text lost, doubled, or two different lines taken for the same one."""
    assert FS.merge_carried(carried, carried, tail, reply, acted) == want
    assert FS.merge_carried("Before.\n\n" + carried, carried, tail, reply, acted) == "Before.\n\n" + want


PROMISES = ["Let me fix it.", "I'll run the tests now.", "I will add the import.", "Now I'm going to restart it.",
            "I'll check the log next.", "Next, I'll rewrite the loop.", "I am going to retry with a longer timeout.",
            "Let me look at the \"load\" function.", "I'll not only fix the test but also the loop.", "I'll now deploy it."]
NOT_PROMISES = ['"Hold the wheel, Markos. I will bring us home."', '"I will find it," he said, "even if I must drink the sea."',
                "I will not start until you say so.", "I'll never touch that file.", "Let me know if you want more.",
                "Say yes and I'll delete it.", "Once you confirm, I'll start.", "She said she would come.",
                "Want me to run it?", "“I'll be back,” said Kosmas.", "The test passes."]


@pytest.mark.parametrize("last", PROMISES)
def test_a_promise_of_the_agents_own_is_read(last):
    """World where it fails: the quote and negation rules (§5AU D-4) hide a real promise."""
    assert A._ends_with_action_promise(f"The run failed. {last}")


@pytest.mark.parametrize("last", NOT_PROMISES)
def test_somebody_elses_line_or_a_refusal_is_not_a_promise(last):
    """World where it fails: a line of dialogue costs a model call."""
    assert not A._ends_with_action_promise(f"The story ends.\n\n{last}")


# ── D-1 / D-6: what the reply says about running ─────────────────────────────
SAID = ["I haven't run it.", "I have not run the script.", "It is untested.", "I did not test it.", "It was not run here.",
        "I didn't execute it.", "This has not been tested yet.", "I couldn't run it in the sandbox.", "Not tested.",
        "I have not tried it."]
NOT_SAID = ["I ran it and it works.", "The tests pass.", "I haven't run into problems.", "It does not run on Windows 7.",
            "Run it with `python app.py`.", "It was not tested by the vendor, but the tests I wrote pass.",
            "I have not changed the config.", "Not all rows were loaded.", "The untested path was removed and the rest passes.",
            "If you have not run it before, install the packages first."]


@pytest.mark.parametrize("reply", SAID)
def test_a_reply_that_says_it_was_not_run(reply):
    """World where it fails: an honest "I haven't run it" gets a second note that says the same and is booked failed."""
    from ghost_agent.core.code_claims import says_not_run
    assert says_not_run(f"I wrote `app.py`. {reply}")


@pytest.mark.parametrize("reply", NOT_SAID)
def test_a_reply_that_does_not_say_so(reply):
    """World where it fails: words that only look like it switch the never-run check off."""
    from ghost_agent.core.code_claims import says_not_run
    assert not says_not_run(f"I wrote `app.py`. {reply}")


@pytest.mark.parametrize("path,runs", [
    ("app.py", 1), ("install.sh", 1), ("index.html", 1), ("server.js", 1), ("logo.svg", 1), ("sum.c", 1), ("lib.mjs", 1),
    ("a/B.PY", 1), ("x.cpp", 1), ("page.htm", 1),
    ("style.css", 0), ("schema.sql", 0), ("letter.tex", 0), ("View.swift", 0), ("notes.md", 0), ("nginx.conf", 0),
    ("data.json", 0), ("Main.java", 0), ("Dockerfile", 0), ("strings.xml", 0), ("diagram.puml", 0)])
def test_the_kinds_the_never_run_check_asks_about(path, runs):
    """World where it fails: a stylesheet is ordered to be run and booked failed — or a script is not asked about."""
    row = {"name": "file_system", "content": f"SUCCESS: Wrote 9000 chars to '{path}'."}
    assert A._never_run(row, "It is written.") is bool(runs)


# ── D-5: how each notification still reaches the owner ───────────────────────
async def test_words_about_notifying_send_nothing_and_ask_nothing(monkeypatch, tmp_path):
    """World where it fails: "my monitoring tool will ping me" puts a "Done — …" on the owner's phone."""
    import ghost_agent.core.autonomous_activity as AA
    sent = []
    monkeypatch.setattr(AA, "get_activity_log",
                        lambda c: SimpleNamespace(record=lambda *a, **k: sent.append(a) or True))
    for i, q in enumerate(["My monitoring tool will ping me every hour. Is that too often?",
                           "Why did you ping me last night?", "Write a cron line that can notify me when the disk is full.",
                           "Explain ferries and notify me when you're done."]):
        d = tmp_path / str(i)
        d.mkdir()
        r = await drive(monkeypatch, d, s(q, Y("Here is the answer to the question.")), rid=f"web-n{i}")
        assert r.calls == 1 and r.final == "Here is the answer to the question."
    assert sent == []


async def test_a_notice_the_model_sends_itself_is_delivered_when_the_request_ends(monkeypatch, tmp_path):
    """World where it fails: removing the backstop took the model's own `notify_operator` with it."""
    import ghost_agent.core.autonomous_activity as AA
    import ghost_agent.tools.notify_tool as NT
    from ghost_agent.utils.logging import request_id_context
    sent = []
    monkeypatch.setattr(AA, "get_activity_log",
                        lambda c: SimpleNamespace(record=lambda *a, **k: sent.append((a, k)) or True))
    monkeypatch.setattr(NT, "get_activity_log", AA.get_activity_log)
    monkeypatch.setattr(NT, "_sent_timestamps", [])
    tok = request_id_context.set("web-n9")
    try:
        ctx = SimpleNamespace()
        await NT.tool_notify_operator(message="The backup is finished.", context=ctx)
        NT.flush_held()
    finally:
        request_id_context.reset(tok)
    assert any("The backup is finished." in str(x) for x in sent)


@pytest.mark.parametrize("text", [
    "Notify me when it's done.", "Run the tests and notify me when you're done.", "please ping me when the build finishes",
    "When done, let me know on slack.", "Can you notify me when it is finished?", "I want you to ping me when it's ready",
    "make sure to notify me when done", "Build it, then notify me.", "Fix it and alert me when it's done",
    "notify me in slack when you're done"])
def test_an_ask_to_be_notified_is_read_for_a_projects_promise(text):
    """World where it fails: the promise stored on a project ("tell me when the project is done") is no longer kept."""
    assert A._user_asked_for_notification(text)


@pytest.mark.parametrize("text", ["Do not notify me.", "Don't ping me when it ends.", "How do I format a slack message?",
                                  "Tell me about ferries.", "The notification icon is broken."])
def test_no_ask_is_read_where_there_is_none(text):
    """World where it fails: a refusal, or any word about messages, stores a promise."""
    assert not A._user_asked_for_notification(text)


# ── D-8: a correction belongs to its conversation ────────────────────────────
async def test_a_correction_marks_the_turn_of_its_own_chat(monkeypatch, tmp_path):
    """World where it fails: two chats both got "Done."; correcting the first marks the second's turn failed."""
    ren = ("call", "file_system", {"operation": "rename", "path": "a.txt", "destination": "b.txt"})
    r = await drive(monkeypatch, tmp_path, s("Rename a.txt to b.txt", ren, Y("Done."), files={"a.txt": "x"}), rid="web-A1")
    ag = r.agent

    async def says_no(_msgs, _text):
        return True
    ag._adjudicate_correction = says_no             # the judge's answer (a model call in the live agent)
    await drive(monkeypatch, tmp_path, s("Delete old.txt", ("call", "file_system", {"operation": "delete", "path": "old.txt"}),
                                         Y("Done."), files={"old.txt": "x"}), agent=ag, rid="web-B1")
    fix = [{"role": "user", "content": "Rename a.txt to b.txt"}, {"role": "assistant", "content": "Done."},
           {"role": "user", "content": "No, that's wrong. I asked for c.txt."}]
    r = await drive(monkeypatch, tmp_path, s("x", Y("Sorry, fixing it.")), agent=ag, rid="web-A2", messages=fix)
    by = {x.user_request: x.outcome for x in r.rows}
    assert by["Rename a.txt to b.txt"] == "failed" and by["Delete old.txt"] != "failed"


async def test_a_correction_with_no_turn_in_its_chat_marks_nothing(monkeypatch, tmp_path):
    """World where it fails: the only recorded "Done." is another chat's, and it is taken for want of a better one."""
    r = await drive(monkeypatch, tmp_path, s("Delete old.txt", ("call", "file_system", {"operation": "delete", "path": "old.txt"}),
                                             Y("Done."), files={"old.txt": "x"}), rid="web-B1")
    fix = [{"role": "user", "content": "Rename a.txt to b.txt"}, {"role": "assistant", "content": "Done."},
           {"role": "user", "content": "No, that's wrong. I asked for c.txt."}]
    ag = r.agent

    async def says_no(_msgs, _text):
        return True
    ag._adjudicate_correction = says_no
    r = await drive(monkeypatch, tmp_path, s("x", Y("Sorry, fixing it.")), agent=ag, rid="web-A2", messages=fix)
    assert all(x.outcome != "failed" for x in r.rows) and len(r.rows) == 2


# ── C-3: any change counts, a probe does not, a loop still ends ──────────────
CLICK = ("call", "browser", {"operation": "interact", "url": "http://localhost:8080/", "actions": [{"click": "#go"}]},
         f"--- BROWSER RESULT ---\nSTATUS: OK\nHTTP_STATUS: 200\nURL: http://localhost:8080/\n{KOS}")


def _between(cmds):
    out = []
    for c in cmds:
        out += [X(c, OK("done")), CLICK]
    return out


async def test_changes_made_outside_file_system_let_the_page_be_checked_again(monkeypatch, tmp_path):
    """World where it fails: `sed -i` on the page's script and a restart do not count as changes, and the check after
    them is refused as "no progress" — the tools close in the middle of a repair."""
    cmds = ["sed -i 's/a/b/' app.js", "systemctl restart web", "npm run build", "git checkout -- app.js", "sed -i 's/c/d/' app.js"]
    r = await drive(monkeypatch, tmp_path, s("The button does nothing, fix it.", CLICK, *_between(cmds), Y("A click opens the page now.")))
    assert r.calls == 12 and r.final == "A click opens the page now."
    assert r.model.alerts() == []


@pytest.mark.parametrize("cmd", ["touch x", "ls -la", "curl -s http://localhost:8080/health"])
async def test_a_useless_command_between_the_same_page_loads_does_not_keep_the_loop_alive(monkeypatch, tmp_path, cmd):
    """World where it fails: `touch x`, load, `touch x`, load … resets the count every time and never ends."""
    r = await drive(monkeypatch, tmp_path, s("The button does nothing, fix it.", CLICK, *_between([cmd] * 20), Y("It is still broken.")))
    assert r.calls < 15 and any("Tools are OFF" in a or "OFF" in a for a in r.model.alerts()), r.model.alerts()


COMMANDS = [
    ("sed -i 's/a/b/' app.js", 1), ("sed -E -i 's/a/b/' app.js", 1), ("sed --in-place 's/a/b/' x", 1),
    ("perl -pi -e 's/a/b/' app.js", 1), ("echo x > out.txt", 1), ("cat a.txt >> b.txt", 1), ("mv a.txt b.txt", 1),
    ("rm old.txt", 1), ("npm install", 1), ("npm run build", 1), ("pip install requests", 1), ("make", 1),
    ("cd app && make all", 1), ("git checkout -- app.js", 1), ("git stash", 1), ("git -C repo pull", 1),
    ("systemctl restart nginx", 1),
    ("python fix.py", 0),                    # not known: a script may change anything or nothing
    ("ls -la", 0), ("cat app.js", 0), ("sed -n '1,20p' app.js", 0), ("grep -rn \"make\" src", 0),
    ("curl -s https://example.org/", 0), ("git status", 0), ("git diff", 0), ("git stash list", 0), ("npm test", 0),
    ("npm list", 0), ("pip list", 0), ("make -n", 0), ("which make", 0), ("echo \"make a cake\"", 0), ("ls 2>/dev/null", 0)]


@pytest.mark.parametrize("cmd,changes", COMMANDS)
def test_which_commands_change_something(cmd, changes):
    """World where it fails: a build or a checkout reads as a look, or a look as a change."""
    from ghost_agent.core.triggers import looks_mutating_command
    assert looks_mutating_command(cmd) is bool(changes)


# ── C-11: the repeat-failure guard looks at the file ─────────────────────────
async def test_a_file_a_script_made_can_be_read(monkeypatch, tmp_path):
    """World where it fails: two reads of a missing file, a script makes it, and the third read is refused as "will
    fail the same way"."""
    def make(sbx):
        (sbx / "out.csv").write_text("id,name\n1,Elena\n")
        return OK("done")
    r = await drive(monkeypatch, tmp_path, s("Make out.csv and read it.", R("out.csv"), R("out.csv"),
                                             ("call", "execute", {"command": "python make.py"}, make), R("out.csv"),
                                             Y("It has one row: Elena.")))
    assert [k for n, k in r.ran if n == "file_system"] and sum(n == "file_system" for n, _ in r.ran) == 3
    assert any("1,Elena" in str(m.get("content")) for m in r.model.payloads[-1]["messages"])


async def test_the_same_read_of_a_file_still_missing_is_refused(monkeypatch, tmp_path):
    """World where it fails: with the file's state in the key nothing is ever "the same call" and the guard is off."""
    r = await drive(monkeypatch, tmp_path, s("Read it.", R("out.csv"), R("out.csv"), R("out.csv"), Y("There is no out.csv.")))
    assert sum(n == "file_system" for n, _ in r.ran) == 2


# ── the words the removed steers left alone ──────────────────────────────────
async def test_the_labels_and_an_unbacked_picture_do_not_change_the_reply(monkeypatch, tmp_path):
    """World where it fails: `PLAN:` is cut from the owner's text (D-11) or a picture line costs a model call (D-12)."""
    for i, text in enumerate(["PLAN: buy the tickets on Monday.\n\nTHOUGHT: go by ferry.",
                              "Write it like this: `![cat](cat.png)`.", "FOCUS TASK: is a label of the old planner."]):
        d = tmp_path / str(i)
        d.mkdir()
        r = await drive(monkeypatch, d, s("How do I write this?", Y(text)))
        assert r.final == text and r.calls == 1


# ── D-9: an absence that is the answer ───────────────────────────────────────
MISSING = ("call", "file_system", {"operation": "delete", "path": "c.txt"})


@pytest.mark.parametrize("sc,outcome", [
    (s("Rename a.txt to b.txt and delete c.txt.",
       ("call", "file_system", {"operation": "rename", "path": "a.txt", "destination": "b.txt"}), MISSING,
       Y("Renamed `a.txt` to `b.txt`. There was no `c.txt` to delete."), files={"a.txt": "x"}), "unknown"),
    (s("Is c.txt there, and is anything on port 5432?", R("c.txt"), X("lsof -i :5432", BAD("")),
       Y("There is no c.txt, and nothing is listening on port 5432.")), "unknown"),
    # the reply does not say it, or says it of another file
    (s("Rename a.txt to b.txt and delete c.txt.",
       ("call", "file_system", {"operation": "rename", "path": "a.txt", "destination": "b.txt"}), MISSING,
       Y("Renamed `a.txt` and deleted `c.txt`."), files={"a.txt": "x"}), "failed"),
    (s("Delete c.txt.", MISSING, Y("There is no `d.txt` here; all is clean.")), "failed"),
], ids=["after_a_change", "with_an_empty_port", "claimed_deleted", "another_file"])
async def test_a_missing_file_is_a_failure_only_when_the_reply_hides_it(monkeypatch, tmp_path, sc, outcome):
    """World where it fails: "there was no c.txt to delete" is booked failed because the turn also renamed a file — or
    any mention of an absence excuses the turn."""
    r = await drive(monkeypatch, tmp_path, sc)
    assert r.outcome == outcome, r.rows[-1].failure_reason


async def test_a_large_script_the_reply_says_was_not_run_is_left_alone(monkeypatch, tmp_path):
    """World where it fails: "I haven't run it" about a long script is sent back with "run it" and booked failed."""
    text = "I wrote `big.py`. I haven't run it."
    r = await drive(monkeypatch, tmp_path, s("Write big.py.", W("big.py", LONG), Y(text)))
    assert r.final == text and r.calls == 2 and r.outcome == "unknown"


def test_a_write_whose_file_name_cannot_be_read_is_still_asked_about():
    """World where it fails: the tool's message is reworded and the never-run check goes silent."""
    assert A._is_unverified_mutation({"name": "file_system", "content": "SUCCESS: wrote the thing (new wording)"})


async def test_a_different_look_each_time_is_no_change_either(monkeypatch, tmp_path):
    """World where it fails: `cat f1.txt`, load, `cat f2.txt`, load … counts every look as a change and never ends."""
    r = await drive(monkeypatch, tmp_path, s("The button does nothing, fix it.", CLICK,
                                             *_between([f"cat f{i}.txt" for i in range(20)]), Y("It is still broken.")))
    assert r.calls < 12        # not the tenth look (`SAME_RESULT_MAX`): the third
