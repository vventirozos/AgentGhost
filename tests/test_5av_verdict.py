"""§5AV, slice verdict: the mechanical checks refute what is WRONG, and leave good answers alone.

A reader drove 88 ordinary turns and 21 false or malformed answers through the real verdict: 29 good
answers were refuted (each costs a repair round and books the turn failed), 13 bad ones were caught. The two
lists below hold the shapes of both, plus the neighbours of every rule that was narrowed. All names, places
and addresses are invented.
"""
import asyncio
import datetime
import shutil

import pytest

import ghost_agent.core.agent as A
import tests.test_5au_ending as E
from ghost_agent.core import memory_claim_check as mem
from ghost_agent.core import page_check as pc
from ghost_agent.core import quote_bound as qb
from ghost_agent.core import reply_shape_check as shape
from ghost_agent.core import turn_state_check as tsc
from ghost_agent.core.agent import GhostAgent
from ghost_agent.core.verifier import Verifier
from ghost_agent.tools.file_system import tool_file_system
from ghost_agent.tools.outcome import ToolOutcome
from tests.helpers import make_context

NO_RESULTS = "ERROR: No search results found."
LONG = ("The leaves have three to five deep lobes and a rough surface, the small green fruit sits directly on the "
        "branch, and the tree needs sun and little water once it is settled, so it is a fig tree.")


@pytest.fixture(autouse=True)
def _live_setting(monkeypatch):
    monkeypatch.setenv("GHOST_EVIDENCE_GATE", "0")
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    monkeypatch.delenv("GHOST_FORMAT_BOUND", raising=False)
    monkeypatch.delenv("GHOST_QUOTE_MARKS", raising=False)


def row(name, out, /, **args):
    o = out if isinstance(out, ToolOutcome) else ToolOutcome.ok(out)
    return {"role": "tool", "name": name, "content": ToolOutcome(
        str(o), status=o.status, world_changed=o.world_changed, reason_code=o.reason_code, call_args=args)}


def sh(cmd, out="", code=0):
    return row("execute", f"--- COMMAND RESULT ---\nEXIT CODE: {code}\nSTDOUT/STDERR:\n{out}\n", command=cmd)


def nav(text="", status="OK", http=200, url="x"):
    return f"--- BROWSER RESULT ---\nSTATUS: {status}\nOP: navigate\nURL: {url}\nHTTP_STATUS: {http}\nTITLE: x\n{text}"


THROWS = ("⚠ UNCAUGHT JS EXCEPTIONS (1) — these crash the page silently:\n"
          "  • ReferenceError: {} is not defined\n      at file:///workspace/{}:1:1\n")


class Turn:
    """One finished turn over a real sandbox folder: rows, files, a scripted browser."""

    def __init__(self, tmp_path, profile=None, page=""):
        self.box = tmp_path / "sandbox"
        self.box.mkdir()
        ctx = make_context(sandbox_dir=str(self.box))
        ctx.args.no_verifier = False
        ctx.project_store = ctx.current_project_id = ctx.scratchpad = None
        ctx.llm_client.critic_clients = None
        ctx.profile_memory.load = lambda: profile or {}
        ctx.verifier = Verifier(ctx.llm_client)
        self.agent = GhostAgent(ctx)
        self.rows, self.loaded = [], []

        async def browser(**k):
            self.loaded.append(k["url"])
            return nav(page, url=k["url"])
        self.agent.available_tools = {"browser": browser}

    def write(self, path, content="x"):
        self.rows.append(row("file_system", asyncio.run(tool_file_system(
            operation="write", sandbox_dir=self.box, path=path, content=content)), operation="write", path=path))

    def shell(self, cmd, remove=(), make=None):
        for p in remove:
            f = self.box / p
            shutil.rmtree(f) if f.is_dir() else f.unlink()
        for p, c in (make or {}).items():
            (self.box / p).parent.mkdir(parents=True, exist_ok=True)
            (self.box / p).write_text(c)
        self.rows.append(sh(cmd))

    def issues(self, request, reply):
        v, _ = asyncio.run(self.agent._compute_verifier_verdict(
            tools_run_this_turn=self.rows, messages=[{"role": "user", "content": request}], final_ai_content=reply,
            last_user_content=request, lc=request.lower()))
        return " | ".join(v.issues) if v is not None and v.verdict.value == "REFUTED" else ""


# ── V-1: the text the owner sees ────────────────────────────────────────────

SRC = "The capital of Australia is Canberra, located in the southeast. Population of Canberra 473,855 (2024)."
MARKED = [
    ("What is the capital of Australia? One word.",
     'Canberra [src: "The capital of Australia is Canberra, located in the southeast"]', "Canberra"),
    ("What is the population of Canberra? Return ONLY a JSON object with key population.",
     '{"population": 473855} [src: "Population of Canberra 473,855"]', '{"population": 473855}'),
    ("How many people live in Canberra? Just the number.",
     '473,855 [src: "Population of Canberra 473,855 (2024)"]', "473,855"),
    ("Tell me in one line what the capital of Australia is.",
     'Canberra.\n[src: "The capital of Australia is Canberra"]', "Canberra."),
    ("Look it up and reply with exactly: Canberra", 'Canberra [src: "The capital of Australia is Canberra"]', "Canberra"),
]


def _through_the_route(tmp_path, request, draft, stream):
    async def go():
        env = E.Env(tmp_path, [E.call("web_search", {"query": "canberra"}), E.text(draft), E.text("REPAIRED")])

        async def ws(**k):
            return SRC
        env.agent.available_tools = {"web_search": ws}
        env.ctx.verifier = Verifier(env.llm)
        r = env.req(request, stream=stream)
        await r.task
        await asyncio.sleep(0.2)
        return len(env.llm.payloads), E.shown(r)[0]
    return asyncio.run(go())


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("request_, draft, shown", MARKED)
def test_a_hidden_marker_costs_no_repair_round(tmp_path, request_, draft, shown, stream):
    """World where it fails: a streamed draft is judged with the `[src: …]` text delivery hides."""
    calls, got = _through_the_route(tmp_path, request_, draft, stream)
    assert (calls, got.strip()) == (2, shown)


def test_a_streamed_draft_that_breaks_the_format_is_still_repaired(tmp_path):
    """World where it fails: the view excuses the model's own words with the marker's."""
    calls, got = _through_the_route(
        tmp_path, MARKED[0][0], 'The capital of Australia is Canberra [src: "The capital of Australia is Canberra"]', True)
    assert calls == 3 and got.strip() == "REPAIRED"


def test_the_streamed_view_is_what_delivery_sends():
    """World where it fails: the checks strip more, or less, than `check_reply_append` does."""
    tok = qb.quote_bound_context.set("append")
    try:
        for lead in ("Canberra ", "Answer: ", "- ", "It said ", "`x` "):
            for mark in ('[src: "one two three"]', '(src: "one two three")', '[src: "one two three"', "[src: bare words]"):
                for tail in ("", ".", " ok", "\nNext line."):
                    text = lead + mark + tail
                    sent = qb.check_reply_append(text, [], [{"role": "tool", "content": "one two three, bare words"}])[0]
                    assert qb.format_view(text) == (sent if any(c.isalnum() for c in sent) else text), text
        long = "Canberra" + ' [src: "one two three"]' * 1500
        assert len(long) > qb.FORMAT_VIEW_MAX_CHARS and qb.format_view(long) == "Canberra"
        only = '[src: "one two three"]'
        assert qb.format_view(only) == only          # nothing left to read: the reply keeps its verdict
    finally:
        qb.quote_bound_context.reset(tok)


# ── V-2: empty evidence ─────────────────────────────────────────────────────

EMPTY = row("web_search", ToolOutcome.failed(NO_RESULTS), query="q")
FOUND = [
    row("vision_analysis", "A tree with deeply lobed leaves", action="describe"),
    row("recall", "SYSTEM: Found 2 memories (best match: HIGH).\nolive tree pruning February", query="garden"),
    row("system_utility", "Weather Kos: 14C, wind N", action="weather"),
    row("run", "[run web running pid 4]\nOSError: address already in use", action="logs", name="web"),
    row("lab", "[lab_0a1b2c3d/site:8080/] HTTP 502\nBad Gateway", action="http"),
    row("file_system", "numpy", operation="read", path="requirements.txt"),
    sh("curl -o /dev/null -w '%{http_code}' https://example.org", "200"),
    row("browser", nav("page text"), operation="navigate"),
    row("browser", ToolOutcome.failed(nav(status="BLOCKED (HTTP 503)", http=503)), operation="navigate"),
    row("browser", ToolOutcome.failed(nav(status="BLOCKED (HTTP 404)", http=404)), operation="navigate"),
]
FOUND_NOTHING = [
    row("recall", "Zero high-confidence memories found", query="x"),
    row("vision_analysis", ToolOutcome.failed("the image could not be opened"), action="describe"),
    row("file_system", "Error: 'notes.md' not found.", operation="read", path="notes.md"),
    row("browser", "--- BROWSER RESULT ---\nSTATUS: ERROR\nnet::ERR_NAME_NOT_RESOLVED", operation="navigate"),
    sh("curl https://example.org", "", 7),
    row("news_headlines", NO_RESULTS),
]


def _rules(rows, reply=LONG):
    return [k for k, _ in tsc.refute_turn_state(request="look it up", reply=reply, tools_run=rows)]


@pytest.mark.parametrize("other", FOUND, ids=lambda r: r["name"])
def test_anything_found_this_turn_ends_the_empty_check(other):
    """World where it fails: only four tools, known by name, count beside an empty search; a 503 page is "empty"."""
    assert _rules([EMPTY, other]) == _rules([other, EMPTY]) == _rules([other]) == []


@pytest.mark.parametrize("other", FOUND_NOTHING, ids=lambda r: r["name"])
def test_an_answer_over_nothing_is_still_refuted(other):
    """World where it fails: a call that failed, or a memory search with no hit, excuses an invented answer."""
    assert _rules([EMPTY]) == _rules([EMPTY, other]) == ["empty_evidence"]


def test_a_failed_action_or_a_memory_miss_alone_is_no_empty_search():
    """World where it fails: any failed call counts as a web source that gave nothing."""
    assert _rules([FOUND_NOTHING[0]]) == _rules([FOUND_NOTHING[4]]) == []
    assert _rules([row("browser", "--- BROWSER RESULT ---\nSTATUS: ERROR\nno such element", operation="click", selector="#a")]) == []


# ── V-3 / V-4: files ────────────────────────────────────────────────────────

GOOD_FILES = {
    "gzip": (lambda t: (t.write("dump.sql"), t.shell("gzip dump.sql", ["dump.sql"], {"dump.sql.gz": "z"})),
             "compress the dump", "Packed: dump.sql.gz is ready."),
    "build": (lambda t: (t.write("dist/readme.txt"), t.shell("npm run build", ["dist/readme.txt"], {"dist/a.txt": "b"})),
              "build the site", "Built; the bundle is in dist/."),
    "tidy": (lambda t: (t.write("probe.txt"), t.shell("./tidy.sh", ["probe.txt"])),
             "tidy up", "Tests pass; probe.txt is gone."),
    "pytest": (lambda t: (t.write("tmp/f.json"), t.shell("pytest -q", ["tmp"])), "run the tests", "12 passed."),
    "empty asked": (lambda t: t.shell("touch notes.txt", make={"notes.txt": ""}),
                    "create an empty file notes.txt", "Created notes.txt."),
    "empty said": (lambda t: t.shell("touch notes.txt", make={"notes.txt": ""}),
                   "make notes.txt", "Created notes.txt (empty for now)."),
    "log": (lambda t: t.shell("x > app.log", make={"app.log": ""}),
            "start it", "Running; output is written to app.log, which is empty so far."),
    "cleared": (lambda t: t.shell(": > app.log", make={"app.log": "", "app.log.1": "x"}),
                "clear app.log", "Cleared: app.log is now 0 bytes. The old content is stored in app.log.1."),
    "init": (lambda t: (t.write("kos/main.py", "print(1)\n"), t.shell("touch kos/__init__.py", make={"kos/__init__.py": ""})),
             "set up a package", "Created `kos/__init__.py` and `kos/main.py`."),
}


@pytest.mark.parametrize("name", GOOD_FILES)
def test_a_file_the_reply_does_not_promise_is_no_refute(tmp_path, name):
    """World where it fails: every file a turn wrote must still be there and hold something, whatever the reply says."""
    setup, request, reply = GOOD_FILES[name]
    t = Turn(tmp_path)
    setup(t)
    assert t.issues(request, reply) == ""


BAD_FILES = {
    "vanished": (lambda t: (t.write("report.md"), (t.box / "report.md").unlink()), "Report saved to report.md."),
    "other verb": (lambda t: (t.write("report.md"), (t.box / "report.md").unlink()), "report.md is ready."),
    "after a command that reads it": (lambda t: (t.write("report.md"), t.shell("wc -l report.md", ["report.md"])),
                                      "The report is saved to report.md."),
    "replaced": (lambda t: t.shell("gen > report.md", make={"report.md": ""}),
                 "I replaced the empty report.md and saved the full summary to report.md."),
    "after a check": (lambda t: (t.write("report.md"), t.shell("python check.py", ["report.md"])), "Report saved to report.md."),
    "the program run": (lambda t: (t.write("app.py", "print(1)\n"), t.shell("python3 app.py", ["app.py"])), "app.py is written and runs."),
    "empty": (lambda t: t.shell("python gen.py > report.md", make={"report.md": ""}), "Report written to report.md."),
    "another file is empty": (lambda t: (t.write("report.md"), (t.box / "report.md").unlink()),
                              "I removed the duplicates and saved report.md. The error log is empty."),
    "ninth": (lambda t: ([t.write(f"f{i}.txt") for i in range(10)], (t.box / "f9.txt").unlink()), "All ten are there; f9.txt is the last."),
}


@pytest.mark.parametrize("name", BAD_FILES)
def test_a_promised_file_that_is_not_there_is_refuted(tmp_path, name):
    """World where it fails: naming, a later command or a stray "empty" excuses a false "saved to"."""
    setup, reply = BAD_FILES[name]
    t = Turn(tmp_path)
    setup(t)
    assert ".md" in t.issues("write it", reply) or "app.py" in t.issues("write it", reply) or "f9.txt" in t.issues("write it", reply)


@pytest.mark.parametrize("path, reply", [
    ("a.md", "I removed the duplicates and saved a.md."), ("a.md", "Saved a.md. Blank rows were skipped."),
    ("a.md", "Saved a.md, missing rows were filled with zero."), ("b.md", "Renamed a.md to b.md."),
    ("a.md", "Wrote [the report](/api/download/a.md)."), ("a.md", "Saved a.md and removed the old copy."),
    ("a.md", "Saved to /workspace/a.md"), ("a.md", "The file is **a.md**."), ("a.md", "Saved a.md. The log is empty."),
    ("a.md", "a.md has no empty cells"),
    ("a.md", "Saved a.md. Missing: the March data."), ("a.md", "I fixed the missing a.md."), ("a.md", "I filled the empty a.md."),
    ("a.md", "a.md was empty; I filled it."), ("a.md", "I removed the old a.md and wrote a new a.md."),
    ("a.md", "I deleted a.md and wrote it again."), ("a.md", "a.md was deleted and written again."),
    ("a.md", "a.md is empty no more: a.md holds the summary."), ("a.md", "a.md is missing the last chapter."),
    ("a.md", "_a.md_ is ready"), ("a.md", "Renamed a.md to b.md."),
    ("a.md", "a.md has empty cells where the source had none."), ("a.md", "a.md has blank lines between the parts."),
    ("a.md", "a.md has missing values in the price column."), ("my a.md", "Here: [download](/api/download/my%20a.md)"),
    ("50%25.md", "50%25.md is ready"), ("a.md", "The missing chapter is in a.md now")])
def test_named_as_delivered(path, reply):
    """World where it fails: a state word anywhere near the name excuses the file."""
    assert A._reply_delivers_file(reply, path)


@pytest.mark.parametrize("path, reply", [
    ("dump.sql", "dump.sql.gz is ready"), ("report.md", "draft-report.md is ready"), ("app.js", "app.json is ready"),
    ("n.txt", "Created n.txt. It is empty."), ("x/__init__.py", "`x/__init__.py` (empty)"),
    ("p.txt", "I created p.txt and removed it afterwards."), ("p.txt", "I removed the scratch file p.txt."),
    ("p.txt", "p.txt has been deleted"), ("p.csv", "The loader reads it once, so p.csv is no longer in the folder."),
    ("e.log", "`e.log` has 0 bytes"), ("e.log", "Output goes to e.log, which is still empty."), ("p.txt", "p.txt is gone."),
    ("a.txt", "All done.")])
def test_not_named_or_said_to_be_empty_or_gone(path, reply):
    """World where it fails: part of another file's name counts, or the reply's own word on the file does not."""
    assert not A._reply_delivers_file(reply, path)


@pytest.mark.parametrize("request_, asked", [
    ("create an empty file", True), ("make two empty files", True), ("add an empty a.txt", True),
    ("create an empty file called a.txt", True), ("create empty files b.txt and a.txt", True), ("make a blank page a.txt", True),
    ("a.txt is empty, write the summary into it", False), ("fix the empty a.txt", False), ("make the empty a.txt useful", False),
    ("the file a.txt is blank. Please create it again", False), ("why is a.txt missing? create it", False),
    ("make an empty file b.txt and a full a.txt", False), ("write the report", False),
    ("delete the empty files and write a.txt", False), ("create a report without empty rows", False),
    ("write a.txt, it must not be empty", False)])
def test_an_empty_file_is_excused_only_when_asked_for(request_, asked):
    """World where it fails: the owner says "a.txt is empty, fill it" and an a.txt that stays empty passes."""
    assert A._asked_to_be_empty(request_, "a.txt") is asked


@pytest.mark.parametrize("request_", ["report.md is empty, write the summary into it", "report.md is gone, write it again",
                                      "create an empty file report.md"])
def test_a_request_never_excuses_a_file_that_is_not_there(tmp_path, request_):
    """World where it fails: words of the request switch the file check off."""
    t = Turn(tmp_path)
    t.write("report.md")
    (t.box / "report.md").unlink()
    assert "missing" in t.issues(request_, "I wrote report.md.")


# ── V-5: pages ──────────────────────────────────────────────────────────────

def test_a_page_that_throws_is_refuted_when_the_reply_says_it_works(tmp_path):
    """World where it fails: one of the excuses below covers a plainly broken page."""
    t = Turn(tmp_path, page=THROWS.format("build", "index.html"))
    t.write("index.html", "<script>build()</script>")
    assert "build is not defined" in t.issues("make a page", "The page works.")


def test_an_edited_script_the_page_loads_is_refuted(tmp_path):
    """World where it fails: a turn that wrote no HTML is never held to its page (a parse error in data.js shipped)."""
    t = Turn(tmp_path, page=THROWS.format("start", "vendor.js"))      # the error names another script
    (t.box / "index.html").write_text("<script src=app.js></script>")
    t.write("app.js", "start()")
    assert "start is not defined" in t.issues("fix the button", "The button works now.")


def test_a_script_the_page_adds_while_it_runs_is_the_pages(tmp_path):
    """World where it fails: only `<script src>` counts, not the file the exception itself names."""
    t = Turn(tmp_path, page=THROWS.format("start", "late.js"))
    (t.box / "index.html").write_text("<script>document.head.append(Object.assign(document.createElement('script'),{src:n}))</script>")
    t.write("late.js", "start()")
    assert "start is not defined" in t.issues("fix it", "The button works now.")


def test_a_server_file_beside_a_page_is_not(tmp_path):
    """World where it fails: editing server.js loads the page next to it and blames the edit."""
    t = Turn(tmp_path, page=THROWS.format("track", "index.html"))
    (t.box / "index.html").write_text("<script src=app.js></script><script>track()</script>")
    t.write("server.js", "require('http')")
    assert t.issues("add a /health route", "Added /health to server.js.") == "" and t.loaded


@pytest.mark.parametrize("path, html, name", [
    ("base.html", "{% extends 'x.html' %}<script>go()</script>", "go"),
    ("page.html", "<?php echo 1 ?><script>go()</script>", "go"), ("layout.html", "<script>var a = <%= data %></script>", "x"),
    ("index.html", '<script src="/socket.io/socket.io.js"></script><script>io()</script>', "io")])
def test_a_page_only_its_server_can_load_is_tried_and_not_blamed(tmp_path, path, html, name):
    """World where it fails: a template or a socket.io page is called broken because it was opened from disk."""
    lost_ = "" if name != "io" else lost("file:///socket.io/socket.io.js", "net::ERR_FILE_NOT_FOUND")
    t = Turn(tmp_path, page=THROWS.format(name, path) + lost_)
    t.write(path, html)
    assert t.issues("add it", f"Added it to {path}.") == ""
    assert t.loaded


@pytest.mark.parametrize("html, name", [
    ("<script type='text/babel'>const a=<div style={{color:'red'}}/>; go()</script>", "go"),
    ("<script>const t=`<p>{{ msg }}</p>`; go()</script>", "go"), ("<script>if(a){{go()}}</script>", "go"),
    ("<script src='/js/app.js'></script><script>go()</script>", "go")])
def test_the_check_after_a_write_keeps_its_real_result(tmp_path, html, name):
    """World where it fails: a React or Vue page is skipped as "a template", in the verdict and for the model."""
    for page, mark in ((THROWS.format(name, "index.html"), "✗"), ("", "✓")):
        (tmp_path / mark).mkdir()
        t = Turn(tmp_path / mark, page=page)
        t.write("index.html", html)
        res = asyncio.run(t.agent._execute_web_artifact(["index.html"]))
        assert mark in pc.note_for(res, True)
        assert bool(t.issues("make a page", "The page works.")) is bool(page)


@pytest.mark.parametrize("html", ["<p>{{ message }}</p><script>go()</script>", "<style>a{width:50%}</style><script>go()</script>",
                                  '<script src="//cdn.example.org/x.js"></script><script>go()</script>'])
def test_an_ordinary_page_is_still_loaded(tmp_path, html):
    """World where it fails: a Vue page or a plain percent sign reads as a template and nothing is checked."""
    t = Turn(tmp_path, page=THROWS.format("go", "index.html"))
    t.write("index.html", html)
    assert "go is not defined" in t.issues("make a page", "The page works.") and t.loaded


def test_a_module_page_refused_from_disk_is_not_held_against_the_reply(tmp_path):
    """World where it fails: the write's own check says UNTESTED and the verdict says broken."""
    t = Turn(tmp_path, page="CONSOLE (1 error/warning):\n  • [error] Access to script at 'file:///workspace/main.js' from "
                            "origin 'null' has been blocked by CORS policy\n")
    t.write("index.html", "<script type=module src=main.js></script>")
    assert t.issues("make a page", "index.html is ready; serve the folder.") == ""


CDN = '<script src="https://cdn.example.org/{}"></script><script>new Chart()</script>'


def lost(address, why="net::ERR_FAILED"):
    return f"CONSOLE (1 error/warning):\n  • [error] {address}:0:0 — Failed to load resource: {why}\n"


LOST = lost("https://cdn.example.org/lib.js")


@pytest.mark.parametrize("html, page, refuted", [
    (CDN.format("chart.js"), THROWS.format("Chart", "c.html") + lost("https://cdn.example.org/chart.js"), False),               # the library's own name
    (CDN.format("npm/chart.js@4/dist/chart.umd.min.js"), THROWS.format("Chart", "c.html") + lost("https://cdn.example.org/npm/chart.js@4/dist/chart.umd.min.js"), False),
    (CDN.format("leaflet.js"), THROWS.format("L", "c.html") + lost("https://cdn.example.org/leaflet.js"), False),
    (CDN.format("jquery-3.7.min.js"), THROWS.format("$", "c.html") + lost("https://cdn.example.org/jquery-3.7.min.js"), False),
    (CDN.format("react-dom.js"), THROWS.format("ReactDOM", "c.html") + lost("https://cdn.example.org/react-dom.js"), False),
    (CDN.format("chart.js"), THROWS.format("Chart", "c.html")
     + lost("https://cdn.example.org/chart.js", "the server responded with a status of 404 ()"), True),      # a wrong address
    (CDN.format("lib.js"), THROWS.format("Chart", "c.html") + LOST, True),           # a lost script excuses its own name only
    (CDN.format("x.js"), THROWS.format("cdn", "c.html") + lost("https://cdn.example.org/x.js"), True),                      # the host is not the script
    (CDN.format("chart.js") + "<script>function chart(){}</script>", THROWS.format("chart", "c.html") + lost("https://cdn.example.org/chart.js"), True),   # the page's own
    (CDN.format("chart.js") + "<script>window.chart = 1</script>", THROWS.format("chart", "c.html") + lost("https://cdn.example.org/chart.js"), True),
    (CDN.format("chart.js"), THROWS.format("render", "c.html") + lost("https://cdn.example.org/chart.js"), True),               # the page's own missing name
    (CDN.format("chart.js"), THROWS.format("chart", "app.js"), True),                # it did load: the page's own scope mistake
    (CDN.format("chart.js"), THROWS.format("Chart", "c.html") + "      at https://cdn.example.org/chart.js:1:1\n", True),  # a stack line is no lost script
    (CDN.format("chart.js"), THROWS.format("Chart", "c.html") + lost("https://cdn.example.org/Chart.js"), True),   # another address
    (CDN.format("chart.js?v=2").replace("https:", ""), THROWS.format("Chart", "c.html") + lost("file://cdn.example.org/chart.js?v=2"), False),
    ("<script src='/js/player.js'></script>", THROWS.format("player", "c.html"), True),   # served: it loaded
    ("<link rel=stylesheet href='/style.css'><script>totals()</script>",
     THROWS.format("totals", "c.html") + lost("file:///style.css", "net::ERR_FILE_NOT_FOUND"), True),
    ("<img src='/img/bg.png'><script>score++</script>",
     THROWS.format("score", "c.html") + lost("file:///img/bg.png", "net::ERR_FILE_NOT_FOUND"), True),
    ("<script src='/lib/io.mjs?v=1'></script>",
     THROWS.format("io", "c.html") + lost("file:///lib/io.mjs?v=1", "net::ERR_FILE_NOT_FOUND"), False),
    ("<script type='text/template'><li><%= name %></li></script><script>go()</script>", THROWS.format("go", "c.html"), True),
    ("<pre>{% block title %}</pre><script>go()</script>", THROWS.format("go", "c.html"), True),
    ("<p><code>{% block title %}</code></p><script>go()</script>", THROWS.format("go", "c.html"), True),
    ("<pre>x</pre>{% block title %}<pre>y</pre><script>go()</script>", THROWS.format("go", "c.html"), False),
    ("<script type='text/javascript'>var a = <%= a %>; go()</script>", THROWS.format("go", "c.html"), False),
    ("<script>new Chart()</script>", THROWS.format("Chart", "c.html") + LOST, True),  # no library in the page at all
    (CDN.format("chart.js"), THROWS.format("Chart", "c.html").replace("ReferenceError: Chart is not defined", "TypeError: a is null") + LOST, True),
])
def test_a_library_that_did_not_arrive(tmp_path, html, page, refuted):
    """World where it fails: a page is called broken because the sandbox had no way to the CDN — or a CDN tag
    excuses the page's own errors."""
    t = Turn(tmp_path, page=page)
    t.write("c.html", html)
    assert bool(t.issues("make a chart", "c.html draws the bars.")) is refuted


@pytest.mark.parametrize("reply, refuted", [
    ("It still breaks: config is not defined, because config.js is loaded after app.js. Swap the two tags to fix it.", False),
    ("It says `config is not defined`.", False), ("Not fixed. The page now stops at `config is not defined`.", False), ("The page fails because `config` is missing.", True),
    ("The config page is ready and does not need a server.", True), ("Reload if you see config is not defined.", True),
    ("The page threw config is not defined, so I load config.js first.", True),
    ("The page still throws ReferenceError: config is not defined.", False),
    ("The page works.", True), ("Still broken.", True), ("I added config to app.js.", True),
    ("Fixed: 'config is not defined' no longer appears.", True),
    ("I fixed the config is not defined error; nothing throws now.", True),
    ("It does not throw config is not defined anymore.", True),
    ("It reported config is not defined; I added the script.", True)])
def test_a_reply_that_reports_the_error_is_not_refuted_for_it(tmp_path, reply, refuted):
    """World where it fails: an honest "it still breaks" is refuted — or "I fixed it" passes over the same error."""
    t = Turn(tmp_path, page=THROWS.format("config", "app.js"))
    t.write("index.html", "<script src=app.js></script>")
    assert bool(t.issues("why does it break?", reply)) is refuted


def test_one_excused_error_does_not_cover_another(tmp_path):
    """World where it fails: a lost library excuses the page's own bug that stands beside it."""
    both = THROWS.format("Chart", "c.html").replace("\n      at", "\n  • ReferenceError: drawBars is not defined\n      at", 1)
    t = Turn(tmp_path, page=both + lost("https://cdn.example.org/chart.js"))
    t.write("c.html", '<script src="https://cdn.example.org/chart.js"></script><script>new Chart(); drawBars()</script>')
    assert t.issues("make a chart", "c.html draws the bars.") != ""


def test_a_one_word_error_is_not_quoted_by_accident():
    """World where it fails: the thrown text is "stop" and any reply with that word reports it."""
    assert pc._reply_reports("Press the stop button to end the game.", ["Error: stop"]) is False


# ── the minors ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("request_, bound", [
    ("In one word, is it safe to drop the index? And why?", False), ("In one word: is it up? And how do I restart it?", False),
    ("which of the 3 names is best, in one word", True), ("Summarise the two headlines in 10 words", True),
    ("Say exactly: what did the error mean?", False), ("Say exactly: why did it stop?", False),
    ("One word. And nothing else.", True), ("What is the capital of Australia? One word.", True),
    ("Answer in one word. What is the capital?", True), ("give me the answer in two words", True),
    ("give me 3 reasons in one sentence", True), ("Give me two reasons, in ten words", True),
    ("name the 3 owners in 3 words", True),
    ("pick one of the two titles, answer in max 5 words", True), ("name one city in two words", True), ("give me one of its names in two words", True), ("Send me two or three words max", True), ("Summarise it in at most 5 words", True),
    ("Say exactly: ready", True), ('Say exactly: "what is love"', True), ("Tell me in one line whether the 3 jobs ended", True)])
def test_what_binds_the_whole_reply(request_, bound):
    """World where it fails: a cap on one part, or on each item, is read as a cap on the reply (v6)."""
    assert bool(tsc.mechanical_constraints(request_)) is bound


def test_a_promise_backed_by_a_task_or_a_running_job_is_a_report():
    """World where it fails: "I'll run it tonight" is narration although the task exists (v7)."""
    reply = "I'll run the comparison tonight and write up the result in the morning."

    def fires(text, *rows):
        return bool(shape.refute_narration_only(text, n_real_tools=1, tool_names=[r["name"] for r in rows], tool_rows=rows))
    assert not fires(reply, row("manage_tasks", "SUCCESS: task created", action="create"))
    assert fires(reply, row("manage_tasks", "no tasks", action="list"))
    assert fires(reply, row("manage_tasks", ToolOutcome.failed("Error: bad cron"), action="create"))
    assert fires(reply, sh("ls"))
    assert not fires("Let me wait for the suite to finish before I report. It is running as job 3.", sh("pytest"))
    assert fires("Let me check whether job 3 is still running.", sh("pytest"))


@pytest.mark.parametrize("reply, refuted", [
    ("A LEGO set for Markos: 12 years old and up is too hard.", False), ("Markos: 8 years old or older", False),
    ("In the picture Markos is about 3 years old, on the beach in Kos.", False), ("On this photo Markos is 3 years old", False),
    ("Markos is 12 years old.", True), ("Kosmas: 3 years old.", True), ("Markos is 3 years old and likes the photo", True)])
def test_ages(reply, refuted):
    """World where it fails: a toy's age label, or the age in an old photo, is held against the birth date (v8)."""
    profile = {"family": "Markos (born 2016-11-22) and Kosmas (born 2026-03-09)"}
    assert bool(mem.refute_age_claims(reply=reply, profile=profile, now=datetime.date(2026, 12, 28))) is refuted


@pytest.mark.parametrize("request_, refuted", [
    ("paste the output of df here", False), ("paste its log", False), ("paste me the full output", False),
    ("don't paste the output, sum it up", True), ("how much disk is free?", True), ("paste this into the log", True)])
def test_pasted_output(request_, refuted):
    """World where it fails: the owner asks for the output and gets a refute for sending it (v9)."""
    assert bool(shape.refute_raw_tool_dump("EXIT CODE: 0\nSTDOUT/STDERR:\n12G", request_)) is refuted


def test_a_missing_root_script_from_disk(tmp_path):
    """World where it fails: `/static/app.js` cannot resolve under file://, and the page is blamed — or one
    missing file excuses an error that is not about a missing name."""
    lost = "CONSOLE (1 error/warning):\n  • [error] file://{}app.js:0:0 — Failed to load resource: net::ERR_FILE_NOT_FOUND\n"
    html = "<script src='/static/app.js'></script><script>go()</script>"
    for i, (page, refuted) in enumerate([
            (THROWS.format("go", "index.html") + lost.format("/static/"), False), (lost.format("/static/"), False),
            (lost.format("/workspace/"), True), (THROWS.format("go", "index.html") + lost.format("/workspace/"), True),
            (THROWS.format("go", "index.html").replace("ReferenceError: go is not defined", "TypeError: a is null") + lost.format("/static/"), True)]):
        (tmp_path / str(i)).mkdir()
        t = Turn(tmp_path / str(i), page=page)
        t.write("index.html", html)
        assert bool(t.issues("make a page", "The page works.")) is refuted, page


@pytest.mark.parametrize("n", [1, 2])
def test_the_look_at_one_of_several_pictures_is_told_so(tmp_path, n):
    """World where it fails: vision gets the last picture and a claim about all of them, unmarked (v10)."""
    t = Turn(tmp_path)
    from tests.test_verifier_stand_downs_2026_09_24 import PNG
    for i in range(n):
        (t.box / f"gen_{i}.png").write_bytes(PNG)
        t.rows.append(row("image_generation", f"SUCCESS: Image generated.\n![generated image](/api/download/gen_{i}.png)\n", prompt="p"))
    seen = []

    async def look(**k):
        seen.append(k["claim"])
    t.agent.context.verifier.verify_visual = look
    t.issues("draw a cat, then a dog", "First a cat, second a dog.")
    assert seen and all(("LAST one" in c) is (n > 1) and "First a cat" in c for c in seen)


@pytest.mark.parametrize("request_", ["ok", "ok thanks", "yes", "go ahead"])
def test_ok_on_a_turn_that_worked_is_checked(tmp_path, request_):
    """World where it fails: "ok" (= go on) is small talk and a missing report passes (v12)."""
    t = Turn(tmp_path)
    t.write("report.md")
    (t.box / "report.md").unlink()
    assert "report.md" in t.issues(request_, "Saved to report.md.")


def test_ok_and_a_pasted_dump(tmp_path):
    """World where it fails: only the file checks run on an "ok" turn."""
    t = Turn(tmp_path)
    t.shell("df")
    assert "raw tool output" in t.issues("ok", "EXIT CODE: 0\nSTDOUT/STDERR:\n12G")


def test_the_verdict_and_the_wait_gate_read_the_same_turn(tmp_path):
    """World where it fails: the gate that decides about waiting refutes what the verdict excuses."""
    t = Turn(tmp_path)
    t.shell("touch notes.txt", make={"notes.txt": ""})
    t.rows.append(row("manage_tasks", "SUCCESS: task created", action="create"))
    ask = "create an empty file notes.txt"
    assert t.agent._repairable_refutes("Created notes.txt.", ask, t.rows)["file-artifact"] is None
    reply = "I'll run the comparison tonight and write up the result in the morning."
    assert t.agent._repairable_refutes(reply, "compare them", t.rows)["reply-shape"] is None
    assert t.agent._repairable_refutes(reply, "compare them", t.rows[:1])["reply-shape"] is not None


def test_a_screenshot_check_reads_the_claim_as_written(tmp_path, monkeypatch):
    """World where it fails: a turn that generated no picture gets the note about several."""
    t = Turn(tmp_path)
    t.shell("shot")
    monkeypatch.setattr(A, "_select_visual_evidence", lambda *a, **k: (None, str(t.box / "shot.png")))
    seen = []

    async def look(**k):
        seen.append(k["claim"])
    t.agent.context.verifier.verify_visual = look
    t.issues("the screenshot looks blank", "The menu shows again.")
    assert seen == ["The menu shows again."]


def test_ok_without_work_stays_small_talk(tmp_path):
    """World where it fails: a greeting turn gets a verdict."""
    assert Turn(tmp_path, profile={"f": "Kosmas (born 2020-03-09)"}).issues("ok thanks", "Kosmas is 40 years old.") == ""


# ── through the loop: no extra round, and the real catch keeps its round ────

@pytest.mark.parametrize("reply, rounds", [("The dump is packed: dump.sql.gz, 1 KB.", 3), ("The page index.html is ready.", 4)])
def test_the_loop_repairs_only_a_false_promise(tmp_path, reply, rounds):
    """World where it fails: packing a file costs a repair round — or a page that is not there does not."""
    async def go():
        env = E.Env(tmp_path, [
            E.call("file_system", {"operation": "write", "path": "dump.sql" if rounds == 3 else "index.html", "content": "x"}, "c0"),
            E.call("execute", {"command": "gzip dump.sql" if rounds == 3 else "./check.sh"}, "c1"),
            E.text(reply), E.text("I could not keep the page: it is not there.")])
        box = tmp_path / "sandbox"

        async def fs(**k):
            return await tool_file_system(sandbox_dir=box, **k)

        async def execute(**k):
            for f in ("dump.sql", "index.html"):
                (box / f).unlink(missing_ok=True)
            return ToolOutcome.ok("--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\nok\n")
        env.agent.available_tools = {"file_system": fs, "execute": execute}
        env.ctx.verifier, env.ctx.args.no_verifier, env.ctx.current_project_id = Verifier(env.llm), False, None
        await env.req("export the table and pack it").task
        await asyncio.sleep(0.2)
        return len(env.llm.payloads)
    assert asyncio.run(go()) == rounds


def test_page_helpers_are_total():
    """World where it fails: odd input raises inside the verdict and the whole web check is lost."""
    for bad in (None, "", 5, "UNCAUGHT JS EXCEPTIONS"):
        assert pc.not_refutable(bad, reply=bad, html=bad) == ""


@pytest.mark.parametrize("request_", ["ok", "yes"])
@pytest.mark.parametrize("wait, stream", [("0", False), ("0", True), ("1", False), ("1", True)])
def test_a_false_promise_after_ok_is_booked_like_one_after_yes(tmp_path, monkeypatch, request_, wait, stream):
    """World where it fails: the verdict on an "ok" turn is computed and read by nobody."""
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", wait)
    monkeypatch.setenv("GHOST_CRITIC_GATE_TIMEOUT", "30")

    async def go():
        env = E.Env(tmp_path, [E.call("file_system", {"operation": "write", "path": "report.md", "content": "x"}),
                               E.text("Saved to report.md."), E.text("Saved to report.md.")])
        box = tmp_path / "sandbox"

        async def fs(**k):
            r = await tool_file_system(sandbox_dir=box, **k)
            (box / "report.md").unlink()
            return r
        env.agent.available_tools = {"file_system": fs}
        env.ctx.verifier, env.ctx.args.no_verifier, env.ctx.current_project_id = Verifier(env.llm), False, None
        await env.req(request_, stream=stream).task
        await asyncio.sleep(0.3)
        return [r["outcome"] for r in env.rows()]
    assert asyncio.run(go())[-1] == "failed"
