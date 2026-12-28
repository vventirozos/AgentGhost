"""§4XO — fixes from the live 3D-Minecraft autoadvance (2026-12-12, reqs a942f841 / 180171c5 and its task turns).

1. An ES-module page was checked over file:// after every web write — a browser never runs module scripts from
   origin 'null' — while the project's own server (run mc-server :8100) served the folder: 17 false "throws on
   load" notes in 4 tasks. A module page is now probed through a running service that covers it.
2. A write of js/terrain.js loaded index.html, which did not load terrain.js: a browser load that ran none of the
   written code. Now a short "not run" note, and no load.
3. The claim gate's page credit read `<script src>` only: a test page that IMPORTED js/textures.js passed, and the
   gate still said "never run" — two forced repair rounds at xhigh. Module imports now count, a few levels down.
4. A self-running test page (tests/check_terrain.html) that loaded clean was listed as "NOT exercised".
5. The verifier's skip line called owner project-task turns "an isolated or test run".
6. The log's figure mask turned "3D" into "#D".

Every test marked "fails before" fails on the tree before §4XO; "guard" tests pin the limits of the new rules.
"""
import asyncio
import os
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from ghost_agent.core import code_claims as C
from ghost_agent.core.agent import GhostAgent

_NAV_OK = ("--- BROWSER RESULT ---\nSTATUS: OK\nOP: navigate\n"
           "URL: file:///workspace/index.html\nHTTP_STATUS: 200\nTITLE: x")


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


# ── 1. module pages are probed through a running service ──────────────────────────────────────────────────

def _bare_agent(tmp_path, monkeypatch):
    agent = GhostAgent.__new__(GhostAgent)
    agent.context = MagicMock()
    browser = AsyncMock(return_value=_NAV_OK)
    agent.available_tools = {"browser": browser}
    monkeypatch.setattr("ghost_agent.tools.file_system.project_scoped_sandbox",
                        lambda ctx, stateful=False: (tmp_path, "/workspace"))
    return agent, browser


def _supervisor(monkeypatch, entries, alive=True):
    sup = MagicMock()
    sup.list_entries.return_value = entries
    sup._entry_alive.return_value = alive
    sup._port_listening.return_value = alive
    monkeypatch.setattr("ghost_agent.sandbox.services.get_service_supervisor", lambda sm: sup)
    return sup


_MODULE_PAGE = '<html><script type="module" src="js/main.js"></script></html>'
_IMPORTMAP_PAGE = ('<html><script type=importmap>{"imports":{"three":"https://cdn.example/three.js"}}</script>'
                   '<script src="js/classic.js"></script></html>')


@pytest.mark.parametrize("page", [_MODULE_PAGE, _IMPORTMAP_PAGE,
                                  "<script TYPE='module'>import './a.js'</script>"])
def test_fails_before_a_module_page_is_probed_through_the_running_service(tmp_path, monkeypatch, page):
    (tmp_path / "index.html").write_text(page)
    agent, browser = _bare_agent(tmp_path, monkeypatch)
    _supervisor(monkeypatch, [{"name": "mc-server", "port": 8100, "workdir": "/workspace"}])
    assert run(agent._execute_web_artifact(["index.html"])) == ("index.html", "")
    assert browser.await_count == 1
    assert browser.call_args.kwargs["url"] == "http://127.0.0.1:8100/index.html"


@pytest.mark.parametrize("entries,alive", [([], True),
                                           ([{"name": "x", "port": 8100, "workdir": "/workspace"}], False),
                                           ([{"name": "x", "port": 8100, "workdir": "/workspace/other"}], True)])
def test_guard_a_module_page_no_live_service_covers_still_loads_from_disk(tmp_path, monkeypatch, entries, alive):
    """With no service the file:// load runs (its failure says why: a module page is broken from disk) — it is
    not skipped like a fetch page."""
    (tmp_path / "index.html").write_text(_MODULE_PAGE)
    agent, browser = _bare_agent(tmp_path, monkeypatch)
    _supervisor(monkeypatch, entries, alive=alive)
    run(agent._execute_web_artifact(["index.html"]))
    assert browser.await_count == 1
    assert browser.call_args.kwargs["url"] == "file:///workspace/index.html"


def test_guard_a_classic_page_stays_on_file_even_with_a_service(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text('<html><script src="app.js"></script><script>var t="module";</script>')
    agent, browser = _bare_agent(tmp_path, monkeypatch)
    _supervisor(monkeypatch, [{"name": "s", "port": 8100, "workdir": "/workspace"}])
    run(agent._execute_web_artifact(["index.html"]))
    assert browser.call_args.kwargs["url"] == "file:///workspace/index.html"


# ── 2. a script no page loads is not "checked" by loading an unrelated page ──────────────────────────────────

def _stub(tmp_path):
    calls = []

    async def probe(written, project_id=None):
        calls.append(list(written))
        return ("index.html", "")

    a = types.SimpleNamespace(available_tools={"browser": object()}, _execute_web_artifact=probe,
                              _scoped_sandbox_for=lambda pid: tmp_path)
    a._page_check_after_write = GhostAgent._page_check_after_write.__get__(a)
    return a, calls


def _wrote(path):
    return f"SUCCESS: Wrote 10 chars to '{path}'. Script-side path (from sandbox cwd): '{path}'."


def _tree(tmp_path, files):
    for rel, text in files.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)


def test_fails_before_a_load_that_ran_none_of_the_written_scripts_says_so(tmp_path):
    _tree(tmp_path, {"index.html": _MODULE_PAGE, "js/main.js": "import * as T from 'three';",
                     "js/terrain.js": "export class Terrain {}"})
    a, calls = _stub(tmp_path)
    note = run(a._page_check_after_write(_wrote("js/terrain.js"), 0, []))
    assert calls == [["js/terrain.js"]]                  # the probe always runs (review 3: never skipped)
    assert "does not cover 'terrain.js'" in note and "'index.html'" in note
    from ghost_agent.core.page_check import checks_in
    assert all("terrain.js" not in str(c) for c in checks_in(note))     # nothing booked for terrain.js


@pytest.mark.parametrize("files,write", [
    ({"index.html": _MODULE_PAGE, "js/main.js": "import { Terrain } from './terrain.js';",
      "js/terrain.js": "x"}, "js/terrain.js"),                                          # imported two levels down
    ({"index.html": "<script type=module>import './js/terrain.js'</script>", "js/terrain.js": "x"},
     "js/terrain.js"),                                                                    # an inline module import
    ({"index.html": '<script src="js/app.js"></script>', "js/app.js": "x"}, "js/app.js"),  # a classic src
    ({"index.html": "<p>x</p>", "css/site.css": "x"}, "css/site.css"),                  # a stylesheet
    ({"index.html": "<p>x</p>", "js/a.js": "x"}, "index.html"),                         # a page itself
])
def test_guard_a_loaded_script_a_style_or_a_page_gets_no_line(tmp_path, files, write):
    _tree(tmp_path, files)
    a, calls = _stub(tmp_path)
    note = run(a._page_check_after_write(_wrote(write), 0, []))
    assert calls == [[write]] and "does not cover" not in note


def test_guard_a_script_with_no_page_at_all_is_left_to_the_probe(tmp_path):
    _tree(tmp_path, {"lib/x.js": "x"})
    a, calls = _stub(tmp_path)
    run(a._page_check_after_write(_wrote("lib/x.js"), 0, []))
    assert calls == [["lib/x.js"]]


@pytest.mark.parametrize("written,keys,line", [
    (["js/main.js", "js/terrain.js"], {"main.js", "terrain.js", "index.html"}, False),    # both ran
    (["js/terrain.js", "css/site.css"], {"index.html"}, False),             # a mix: no claim about it
    (["js/terrain.js", "js/trees.js"], {"main.js", "index.html"}, True),
    (["js/Terrain.js"], {"terrain.js"}, False),                             # keys are case-folded
])
def test_the_line_reads_the_probes_own_ran_list(written, keys, line):
    from ghost_agent.core.agent import _unrun_scripts_note
    got = _unrun_scripts_note(written, keys, "index.html")
    assert bool(got) is line
    if line:
        assert "'terrain.js', 'trees.js'" in got and "reaches them" in got and "imports them" in got
        assert "not traced" in got                              # review 4: says what the trace cannot see


def test_review4_only_the_scripts_the_load_missed_are_named():
    from ghost_agent.core.agent import _unrun_scripts_note
    got = _unrun_scripts_note(["js/a.js", "js/b.js"], {"a.js", "index.html"}, "index.html")
    assert "'b.js'" in got and "'a.js'" not in got and "reaches it" in got


# ── 3. the claim gate credits ES-module imports ────────────────────────────────────────────────────────────

def _w(path, content=None):
    args = {"operation": "write", "path": path}
    if content is not None:
        args["content"] = content
    return {"name": "file_system", "arguments": args, "content": _wrote(path)}


def _b(url, ok=True, extra=""):
    return {"name": "browser", "arguments": {"operation": "navigate", "url": url},
            "content": "--- BROWSER RESULT ---\nSTATUS: " + ("OK" if ok else "FAILED") + "\n" + extra}


_TEST_PAGE = ('<script type="importmap">{}</script>\n<script type="module">\n'
              "import { Terrain } from '../js/terrain.js';\nnew Terrain();\n</script>")


@pytest.mark.parametrize("url", ["http://localhost:8100/tests/check_terrain.html",
                                 "http://127.0.0.1:8100/tests/check_terrain.html",
                                 "file:///workspace/tests/check_terrain.html"])
def test_fails_before_an_inline_module_import_is_a_run_of_the_module(url):
    rows = [_w("js/terrain.js", "export class Terrain {}"), _w("tests/check_terrain.html", _TEST_PAGE), _b(url)]
    assert C.unbacked_code_writes(rows) == ([], [])


def test_fails_before_imports_are_followed_down_the_chain():
    rows = [_w("js/textures.js", "export const T = 1;"),
            _w("js/terrain.js", "import { T } from './textures.js';\nexport class Terrain {}"),
            _w("tests/check_terrain.html", _TEST_PAGE), _b("http://localhost:8100/tests/check_terrain.html")]
    assert C.unbacked_code_writes(rows) == ([], [])


def test_fails_before_a_module_src_page_runs_what_its_module_imports():
    rows = [_w("index.html", _MODULE_PAGE), _w("js/main.js", "import './world/gen.js';"),
            _w("js/world/gen.js", "export {}"), _b("file:///workspace/index.html")]
    assert C.unbacked_code_writes(rows) == ([], [])


def test_fails_before_a_module_on_disk_carries_the_chain(tmp_path, monkeypatch):
    """terrain.js was written by an earlier task (on disk, not in this request): its import of textures.js is
    read from the workspace."""
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    _tree(tmp_path / "sandbox", {"js/terrain.js": "import { T } from './textures.js';"})
    rows = [_w("js/textures.js", "export const T = 1;"), _w("tests/check_terrain.html", _TEST_PAGE),
            _b("http://localhost:8100/tests/check_terrain.html")]
    assert C.unbacked_code_writes(rows) == ([], [])


@pytest.mark.parametrize("rows,never", [
    # the page imports terrain.js only: trees.js was not run by the load
    ([_w("js/terrain.js", "x"), _w("js/trees.js", "x"), _w("tests/check_terrain.html", _TEST_PAGE),
      _b("http://localhost:8100/tests/check_terrain.html")], ["js/trees.js"]),
    # a failed load and a page that threw run nothing
    ([_w("js/terrain.js", "x"), _w("tests/check_terrain.html", _TEST_PAGE),
      _b("http://localhost:8100/tests/check_terrain.html", ok=False)], ["js/terrain.js"]),
    ([_w("js/terrain.js", "x"), _w("tests/check_terrain.html", _TEST_PAGE),
      _b("http://localhost:8100/tests/check_terrain.html", extra="UNCAUGHT JS EXCEPTIONS:\nTypeError")],
     ["js/terrain.js"]),
    # an import inside a classic (non-module) inline script is not a module load
    ([_w("js/terrain.js", "x"), _w("tests/p.html", "<script>import('../js/terrain.js')</script>"),
      _b("file:///workspace/tests/p.html")], ["js/terrain.js"]),
    # a write AFTER the load is not run by it
    ([_w("tests/check_terrain.html", _TEST_PAGE), _b("http://localhost:8100/tests/check_terrain.html"),
      _w("js/terrain.js", "x")], ["js/terrain.js"]),
    # another host's page is not ours
    ([_w("js/terrain.js", "x"), _w("tests/check_terrain.html", _TEST_PAGE),
      _b("https://example.org/tests/check_terrain.html")], ["js/terrain.js", "tests/check_terrain.html"]),
])
def test_guard_module_credit_needs_a_clean_load_that_imports_it(rows, never):
    assert C.unbacked_code_writes(rows)[0] == never


def test_guard_an_import_cycle_ends():
    rows = [_w("a.js", "import './b.js';"), _w("b.js", "import './a.js';"),
            _w("index.html", "<script type=module>import './a.js'</script>"), _b("file:///workspace/index.html")]
    assert C.unbacked_code_writes(rows) == ([], [])


# ── 4. a self-running test page is exercised by its load ─────────────────────────────────────────────────

def _page_write(path):
    return {"name": "file_system", "args": {"operation": "write", "path": path,
                                            "content": "<script type=module>import '../js/t.js'</script>"},
            "content": _wrote(path)}


def _nav(url, status="OK"):
    return {"name": "browser", "args": {"operation": "navigate", "url": url},
            "content": f"--- BROWSER RESULT ---\nSTATUS: {status}\n"}


@pytest.mark.parametrize("page", ["tests/check_terrain.html", "tests/terrain_render.html", "app/test_page.html",
                                  "web/x.spec.html", "spec/a.html"])
def test_fails_before_a_loaded_test_page_is_not_listed_unexercised(page):
    from ghost_agent.core.task_state import untested_pages
    rows = [_page_write(page), _nav(f"http://localhost:8100/{page}")]
    assert untested_pages(rows) == []


@pytest.mark.parametrize("page", ["index.html", "checkout.html", "contest/index.html", "latest/app.html"])
def test_guard_an_app_page_still_needs_a_click(page):
    from ghost_agent.core.task_state import untested_pages
    rows = [_page_write(page), _nav(f"http://localhost:8100/{page}")]
    assert untested_pages(rows) == [page]


def test_guard_a_failed_load_of_a_test_page_exercises_nothing():
    from ghost_agent.core.task_state import untested_pages
    rows = [_page_write("tests/check_terrain.html"), _nav("http://localhost:8100/tests/check_terrain.html", "ERROR")]
    assert untested_pages(rows) == ["tests/check_terrain.html"]


# ── 5. the verifier's skip line names a project task's turn ──────────────────────────────────────────────

@pytest.mark.parametrize("label,want", [("ptask", "a project task's turn"), ("leaf", "a project task's turn"),
                                        ("", "an isolated or test run"), ("user", "an isolated or test run")])
def test_fails_before_the_skip_line_names_a_task_turn(monkeypatch, label, want):
    import ghost_agent.core.agent as A
    said = []
    monkeypatch.setattr(A, "pretty_log", lambda title, msg, **kw: said.append(msg))
    agent = GhostAgent.__new__(GhostAgent)
    agent.context = types.SimpleNamespace(verifier=None, turn_origin_label=label)
    agent._record_late_verdict(None, "t1", last_tool="file_system", n_tools=3)
    assert any(want in m for m in said), said


# ── 6. the log mask keeps a number that names a thing ────────────────────────────────────────────────────

@pytest.mark.parametrize("line,masked", [
    ("a browser 3D Minecraft clone", "a browser 3D Minecraft clone"),           # fails before
    ("rendered at 1080p on 64GB, 2FA on", "rendered at 1080p on 64GB, 2FA on"),  # fails before
    # guards: amounts, figures, long references and numbers after letters stay masked
    ("up 3.5% to $1,200", "up # to #"), ("5k shares, 1.2M, 3bn", "#k shares, #M, #bn"),
    ("100USD and 40eur", "#USD and #eur"), ("4K screen", "#K screen"), ("MP3 GR16", "MP# GR#"),
    ("Ref 12345678a", "Ref #a"), ("value 12.5 -3", "value # #"), ("3%off", "#off"),
    ("project 41f745517fe4 done", "project 41f745517fe4 done"),
])
def test_the_mask_keeps_names_and_hides_amounts(line, masked):
    from ghost_agent.core.progress import mask_figures
    assert mask_figures(line) == masked


# ── battery-driven pins (scripts/mutate_4xo.py) ──────────────────────────────────────────────────────────

def test_fails_before_a_re_export_is_a_load_too():
    rows = [_w("js/a.js", "export { T } from './b.js';"), _w("js/b.js", "export const T = 1;"),
            _w("tests/p.html", "<script type=module>import { T } from '../js/a.js';</script>"),
            _b("file:///workspace/tests/p.html")]
    assert C.unbacked_code_writes(rows) == ([], [])


@pytest.mark.parametrize("page,never", [
    ("<script type=module>b.onclick = () => import('../js/a.js');</script>", ["js/a.js"]),    # a handler's import
    ("<script type=module>// import '../js/a.js'\n</script>", ["js/a.js"]),                    # a comment
    ("<script type=module>/* import '../js/a.js' */</script>", ["js/a.js"]),
    ("<script type=module>console.log(\"import '../js/a.js'\")</script>", ["js/a.js"]),        # a string
])
def test_review_an_import_that_does_not_run_at_load_credits_nothing(page, never):
    rows = [_w("js/a.js", "export const A = 1;"), _w("tests/p.html", page), _b("file:///workspace/tests/p.html")]
    assert C.unbacked_code_writes(rows)[0] == never


@pytest.mark.parametrize("line,masked", [
    ("value 12 and 7", "value # and #"), ("AB12cd", "AB#cd"), ("the 4th try", "the 4th try"),
    ("60fps at 3GHz, 16px, 200ms", "60fps at 3GHz, 16px, 200ms"),
    # §4XO review: an unknown tail is a figure — the allow-list, not a list of amount words
    ("sold 1200euros", "sold #euros"), ("2500USDT", "#USDT"), ("100btc", "#btc"), ("4200shares", "#shares"),
    ("cut 50bps", "cut #bps"), ("3x leverage", "#x leverage"), ("PIN 4821abc", "PIN #abc"),
    ("account 1234ABCD5678", "account #ABCD#"), ("2kids", "#kids"), ("12D", "#D"),
    # review 2: pence and long "ordinals" are figures; the standard video lines stay names
    ("it costs 250p a share", "it costs #p a share"), ("pay 1999p", "pay #p"), ("refund 1200i", "refund #i"),
    ("card 4821st", "card #st"), ("the 21st", "the 21st"), ("720p and 2160p", "720p and 2160p"),
])
def test_the_mask_edges(line, masked):
    from ghost_agent.core.progress import mask_figures
    assert mask_figures(line) == masked


# ── 7. a whole navigate preview is a read (§4XO-7, req 9B 23:01:13) ─────────────────────────────────────

def _nav_row(url, length, truncated):
    from ghost_agent.tools.outcome import ToolOutcome
    text = (f"--- BROWSER RESULT ---\nSTATUS: OK\nOP: navigate\nURL: {url}\nHTTP_STATUS: 200\nTITLE: TERRAIN_CHECK 18/18\n"
            f"LENGTH: {length}{' (truncated)' if truncated else ''}\n--- PAGE TEXT (capped preview) ---\nPASS 1\nPASS 2")
    return {"role": "tool", "tool_call_id": "c", "name": "browser",
            "content": ToolOutcome.ok(text, call_args={"operation": "navigate", "url": url})}


def test_fails_before_a_whole_preview_is_named_whole():
    from ghost_agent.core.agent import _browser_loaded_but_never_extracted, _last_load_was_whole
    u = "http://localhost:8100/tests/check_terrain.html"
    rows = [_nav_row(u, 713, False), _nav_row(u, 713, False)]
    assert _browser_loaded_but_never_extracted(rows, u) is True     # the tools-kept ladder (review 2: not the generic)
    assert _last_load_was_whole(rows, u) == u
    assert _last_load_was_whole([_nav_row(u, 9477, True)], u) == ""
    assert _last_load_was_whole([_nav_row(u, 713, False), _nav_row(u, 9477, True)], u) == ""   # the LATEST load
    assert _last_load_was_whole([_nav_row("http://localhost:8100/x.html", 7, False)], u) == ""
    mixed = "http://localhost:8100/Game/Index.html"                    # review 3: the url as written, not lower-cased
    assert _last_load_was_whole([_nav_row(mixed, 9, False)], mixed.lower()) == mixed


@pytest.mark.parametrize("rows_fn", [
    lambda u: [_nav_row(u, 9477, True), _nav_row(u, 9477, True)],                     # a cut preview: steer
    lambda u: [_nav_row("http://localhost:8100/other.html", 20, False), _nav_row(u, 9477, True)],  # whole, other page
])
def test_guard_a_cut_preview_is_still_steered(rows_fn):
    from ghost_agent.core.agent import _browser_loaded_but_never_extracted
    u = "http://localhost:8100/tests/check_terrain.html"
    assert _browser_loaded_but_never_extracted(rows_fn(u), u) is True


def test_guard_a_quoted_length_line_in_page_text_is_not_the_header():
    from ghost_agent.core.agent import _whole_preview
    # the page's own text mentions the marker — only a LENGTH line immediately before the block counts
    page = ("--- BROWSER RESULT ---\nLENGTH: 9477 (truncated)\n--- PAGE TEXT (capped preview) ---\n"
            "docs: LENGTH: 12\n--- PAGE TEXT (capped preview) ---\n")
    assert _whole_preview(page) is False


# ── review round 1 (fresh reader) ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("line,local", [
    ("  • [error] http://127.0.0.1:8100/js/player.js:0:0 — Failed to load resource: the server responded with "
     "a status of 404 (File not found)", True),
    ("  • [error] js/player.js:0:0 — Failed to load resource: the server responded with a status of 404 (Not Found)",
     True),
    ("  • [error] https://cdn.example.org/three.module.js:0:0 — Failed to load resource: the server responded with "
     "a status of 404 ()", False),                                                       # another host: the world
    ("  • [error] http://127.0.0.1:8100/data/level.json:0:0 — Failed to load resource: the server responded with "
     "a status of 404 ()", False),                                                       # not a script
    # review 2: the runner now keeps the whole url of a failed resource — a script at the server root, a CDN
    ("  • [error] http://127.0.0.1:8100/main.js:0:0 — Failed to load resource: the server responded with a status "
     "of 404 (File not found)", True),
    ("  • [error] https://unpkg.com/three/examples/jsm/OrbitControls.js:0:0 — Failed to load resource: the server "
     "responded with a status of 404 ()", False),
    ("  • [error] unpkg.com/x.js:0:0 — Failed to load resource: the server responded with a status of 404 ()", False),
])
def test_review_a_404_of_an_own_script_over_http_is_a_failed_load(line, local):
    from ghost_agent.core.agent import _local_load_failures
    got = _local_load_failures("CONSOLE (1 error/warning):\n" + line)
    assert bool(got) is local
    if local:
        assert "404" in got and "file://" not in got.split("\n")[-1]
        assert not C._load_was_clean({"content": "--- BROWSER RESULT ---\nSTATUS: OK\n" + line})


@pytest.mark.parametrize("url", ["http://localhost:8100/index.html", "http://127.0.0.1:8100/",
                                 "http://localhost:3000/other-app/", "http://localhost:8100/tests/other.html"])
def test_review_another_load_does_not_exercise_a_test_page(url):
    from ghost_agent.core.task_state import untested_pages
    rows = [_page_write("tests/check_terrain.html"), _nav(url)]
    assert untested_pages(rows) == ["tests/check_terrain.html"]


def test_review_a_test_page_served_from_its_own_folder_counts():
    from ghost_agent.core.task_state import untested_pages
    rows = [_page_write("tests/check_terrain.html"), _nav("http://localhost:8200/check_terrain.html")]
    assert untested_pages(rows) == []


# ── review round 2 ───────────────────────────────────────────────────────────────────────────────────────

def _console(text, url):
    from ghost_agent.tools import browser_runner as BR
    handlers = {}
    page = types.SimpleNamespace(on=lambda ev, fn: handlers.__setitem__(ev, fn))
    _errs, msgs = BR._attach_diagnostics(page)
    msg = types.SimpleNamespace(type="error", text=text, location={"url": url, "lineNumber": 0, "columnNumber": 0})
    handlers["console"](msg)
    return msgs


def test_review2_the_runner_keeps_a_failed_resources_whole_url():
    got = _console("Failed to load resource: the server responded with a status of 404 (File not found)",
                   "http://localhost:8100/js/player.js")
    assert got and got[0]["loc"] == "http://localhost:8100/js/player.js:1:1"
    other = _console("Uncaught TypeError: x", "http://localhost:8100/js/player.js")
    assert other[0]["loc"] == "js/player.js:1:1"


# ── review round 3 ───────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("url,page,named", [
    ("http://localhost:8000/tests/", "tests/index.html", True),          # a folder URL serves its index.html
    ("http://x/check%20page.html", "tests/check page.html", True),       # percent-encoded
    ("http://x/a/", "tests/index.html", False),
    ("http://localhost:8100/", "app/tests/index.html", False),           # review 4: the site root names no folder
    ("http://localhost:8100/index.html", "app/tests/index.html", False),
    ("http://localhost:8100/", "index.html", True),
])
def test_review3_a_test_page_by_its_folder_or_encoded_url(url, page, named):
    from ghost_agent.core.task_state import _url_names_page
    assert _url_names_page(url, page) is named


@pytest.mark.parametrize("text,want", [
    ("// TODO: also /* globs\nimport './a.js';\nimport './b.js';\n/* note */", ["./a.js", "./b.js"]),
    ('const s = "x /* y";\nimport \'./a.js\';\n/* n */', ["./a.js"]),
    ("const a = 1/* old\nimport './old.js'\n*/\nimport './real.js';", ["./real.js"]),
    ("/* a *//*\nimport './old.js'\n*/", []),
    ("go(); // x; import './b.js'", []),
    ("const t = `\nimport x from './tpl.js'\n`;\nimport './real.js';", ["./real.js"]),   # a template is text
])
def test_review4_comments_are_stripped_in_one_pass_that_knows_strings(text, want):
    assert C._IMPORT_REL_RE.findall(C._code_only(text)) == want


def test_review3_a_slash_star_in_a_string_does_not_hide_imports():
    text = 'const pat = "assets/*.png";\nimport "./a.js";\nimport "./terrain.js"; // done */'
    assert C._IMPORT_REL_RE.findall(C._code_only(text)) == ["./a.js", "./terrain.js"]
    assert C._IMPORT_REL_RE.findall(C._code_only("/* import './z.js' */\nimport './b.js'")) == ["./b.js"]


@pytest.mark.parametrize("line,masked", [("111th", "#th"), ("the 11th", "the 11th"), ("112th", "#th")])
def test_review3_ordinals_are_two_digits(line, masked):
    from ghost_agent.core.progress import mask_figures
    assert mask_figures(line) == masked


def test_fails_before_a_symbols_call_without_a_name_points_to_outline(tmp_path):
    # req 79 23:11:27: symbols(path=js/terrain.js) ×2 — the model wanted the file's outline
    from ghost_agent.tools.file_system import tool_file_system
    out = run(tool_file_system(operation="symbols", sandbox_dir=tmp_path, path="js/terrain.js"))
    assert getattr(out, "is_rejection", False) and "operation='outline' with its path" in str(out)


def test_review4_an_escaped_quote_does_not_end_the_string():
    text = 'const s = "a \\" /* not a comment";\nimport "./a.js";\nconst t = "*/";'
    assert C._IMPORT_REL_RE.findall(C._code_only(text)) == ["./a.js"]


# ── review round 5 ───────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("page", [
    '<!-- <script type="module">import {a} from "./js/a.js";</script> -->',            # a commented-out module
    "<script type=module>const s = \"x; import y from './js/a.js'\";</script>",         # an import in a string
    "<script type=module>const s = '}import \"./js/a.js\"';</script>",
    '<script type="module-shim">import "./js/a.js";</script>',                          # not run natively
])
def test_review5_text_that_only_looks_like_an_import_credits_nothing(page):
    rows = [_w("js/a.js", "export const A = 1;"), _w("index.html", page), _b("http://localhost:8000/index.html")]
    assert C.unbacked_code_writes(rows)[0] == ["js/a.js"]


def test_review5_the_import_pattern_has_no_backtracking_blowup():
    import time
    t0 = time.monotonic()
    C._IMPORT_REL_RE.findall(";import " + " " * 4000 + "x")
    C._IMPORT_REL_RE.findall("}export a" * 2000)
    assert time.monotonic() - t0 < 1.0


def test_review5_a_cjs_script_gets_the_line_too():
    from ghost_agent.core.agent import _unrun_scripts_note
    assert "'a.cjs'" in _unrun_scripts_note(["js/a.cjs"], {"index.html"}, "index.html")


# ── full log re-read (thinking included): where the design confused the model ─────────────────────────────

@pytest.mark.parametrize("label,task", [("ptask", True), ("leaf", True), ("", False), (None, False)])
def test_fails_before_a_task_turn_is_not_told_it_will_be_woken(label, task):
    # req 79 23:28:38: "FINISH YOUR TURN NOW … you will be woken" — the job finished 14 s later, the wake was
    # deferred behind the owner's autoadvance, and the task ended mid-debug
    from ghost_agent.tools import execute as X
    ctx = types.SimpleNamespace(turn_origin_label=label)
    job = {"id": "job-5072f5bb", "log": ".jobs/job-5072f5bb.log", "started_at": 0, "deadline_at": 0}
    text = X._promotion_banner(job, 90, "job-5072f5bb", task_turn=X._in_task_turn(ctx))
    assert ("no wake-up brings its result back into this task" in text) is task
    assert ("You will be woken" in text) is (not task)
    assert "run(action='collect', name='job-5072f5bb')" in text


def test_fails_before_the_browser_says_it_reaches_run_servers():
    # 3 of 5 log readers: the model asked itself 6–7 times per task whether the browser can reach localhost:8100
    from ghost_agent.tools.registry import TOOL_DEFINITIONS
    d = next(t["function"]["description"] for t in TOOL_DEFINITIONS if t["function"]["name"] == "browser")
    assert "A workspace server you started with the `run` tool (where='workspace') is reachable" in d
    assert "a lab's or kept app's server is not" in d
    assert "may still show its placeholder to a fresh extract_text" in d       # req 9B: "PENDING"


def test_fails_before_raw_playwright_is_told_the_port_when_tor_proxy_is_unset():
    # req 79 23:14–23:17: TOR_PROXY is set only in a stateful cell; a script got KeyError, then a DNS-blocked run
    from ghost_agent.tools.registry import TOOL_DEFINITIONS
    d = next(t["function"]["description"] for t in TOOL_DEFINITIONS if t["function"]["name"] == "execute")
    assert "os.environ['TOR_PROXY']" not in d
    assert d.count("os.environ.get('TOR_PROXY', 'socks5://127.0.0.1:9050')") == 2


def test_fails_before_the_repair_alert_fits_a_module_task():
    # req 13 22:46: "run its tests/check_page.py click check" — no such file yet, and terrain.js has nothing to click
    rows = [_w("js/terrain.js", "export class T {}")]
    d = C.unbacked_claim_directive("Done — it works.", rows)
    assert "load the page or test page that runs it" in d and "for a page with controls" in d


def test_fails_before_a_dash_filename_with_content_is_told_how_to_run_it(tmp_path):
    from ghost_agent.tools.execute import tool_execute
    out = run(tool_execute(filename="-", content="print(1)", sandbox_dir=tmp_path, sandbox_manager=object()))
    assert "leave `filename` out" in str(out) and "'-' is not a script name" in str(out)
    plain = run(tool_execute(filename="data.csv", sandbox_dir=tmp_path, sandbox_manager=object()))
    assert "leave `filename` out" not in str(plain)


def test_fails_before_the_promise_alert_does_not_contradict_the_job_banner():
    # req 18 23:41: banner "you will be woken" → reply "when the job delivers I'll reconcile" → alert "nothing runs"
    from ghost_agent.core import agent as A
    from ghost_agent.sandbox.jobs import PROMOTED_RESULT_BANNER
    rows = [{"name": "execute", "content": PROMOTED_RESULT_BANNER
             + "\n▎ Still running at 91s — promoted to background job job-4ad342c5."}]
    t = A._promise_alert_text("I'll reconcile those four failures.", rows)
    assert "run(action='status', name='job-4ad342c5')" in t and "STILL RUNNING" in t
    assert "nothing runs afterwards" not in t and "new turn" not in t
    # r7 M2: a task turn is told nothing comes back into it
    tt = A._promise_alert_text("I'll reconcile those four failures.", rows, task_turn=True)
    assert "nothing brings the job's result back into it" in tt and "STILL RUNNING" not in tt
    # r7 m3: once collected, a promise is an ordinary one
    done = rows + [{"name": "run", "arguments": {"action": "collect", "name": "job-4ad342c5"}, "content": "exit=1"}]
    assert "nothing runs afterwards" in A._promise_alert_text("I'll fix the failing test.", done)
    plain = A._promise_alert_text("Let me fix it.", [{"name": "execute", "content": "EXIT CODE: 1"}])
    assert "nothing runs afterwards" in plain and "run(action='status'" not in plain


@pytest.mark.parametrize("by,skip", [("sub-ptask-2a733bda084d-7976df", True), ("180171c5de2940e1", False),
                                      ("", False), (None, False), ("sub-job-5072f5bb", False)])
def test_fails_before_a_task_turns_job_is_not_woken_later(by, skip):
    # job-5072f5bb: deferred behind the owner's run that closed the task, then woke at 23:49 redoing settled work
    import ghost_agent.main as M
    assert M._started_by_task_turn({"started_by": by}) is skip


def test_fails_before_the_landed_line_reads_the_exit_like_collect():
    # "job-4ad342c5 done (exit 0)" while `run collect` said exit=1 (the ERR trap recorded 4 failed checks)
    import ghost_agent.main as M
    from ghost_agent.tools import execute as X
    seen = {}
    sup = types.SimpleNamespace(log_tail=lambda jid, n: "FAIL trees\n", sandbox=types.SimpleNamespace(host_workspace="/x"))
    orig = (X.status_failures_of_job, X._normalise_exit)
    X.status_failures_of_job = lambda cmd, ws: (seen.setdefault("ws", ws), ["f"])[1]
    X._normalise_exit = lambda cmd, code, tail, fails: (seen.update(args=(cmd, code, tail, fails)), 1)[1]
    try:
        got = run(M._job_exit_reading({"id": "job-1", "exit_code": 0, "command": "bash c.sh"}, sup))
    finally:
        X.status_failures_of_job, X._normalise_exit = orig
    assert got == 1 and seen["args"] == ("bash c.sh", 0, "FAIL trees\n", ["f"]) and seen["ws"] == "/x"
    assert run(M._job_exit_reading({"id": "j", "exit_code": None}, sup)) is None
    assert run(M._job_exit_reading({"id": "j", "exit_code": 3}, None)) == 3


def test_fails_before_the_execute_description_tells_task_turns_to_collect():
    # r6 MAJOR: the description's "do not poll it — finish your turn: its result is delivered" sat beside the banner
    from ghost_agent.tools.registry import TOOL_DEFINITIONS
    d = next(t["function"]["description"] for t in TOOL_DEFINITIONS if t["function"]["name"] == "execute")
    assert "in a project task's turn nothing is delivered" in d


# ── req e0d3c676 "deploy it": the game went to /srv/site, nginx kept serving the placeholder in /app ─────────

@pytest.mark.parametrize("app,refused", [
    ({"name": "mc", "member": "site", "port": 8080, "cmd": "python3 -m http.server 8080 --bind 0.0.0.0",
      "health": {"http": "/index.html"}, "workdir": "/srv/site"}, ("cmd", "workdir")),        # the live call
    ({"name": "mc"}, ()),
    ({"name": "mc", "member": "site", "port": 8080}, ()),
    ({"name": "mc", "workdir": "/app/"}, ()),
    ({"name": "mc", "port": "8080"}, ()),
    ({"name": "mc", "port": 9000}, ("port",)),
    ({"name": "mc", "member": "web"}, ("member",)),
])
def test_fails_before_a_static_site_keep_cannot_override_its_server(app, refused):
    from ghost_agent.tools import labs as LB
    msg = LB._static_site_override("static-site", app)
    for k in ("cmd", "workdir", "port", "member"):
        assert (f"params.app.{k}" in msg) is (k in refused)
    assert bool(msg) is bool(refused)
    assert LB._static_site_override("python-app", app) == ""


@pytest.mark.parametrize("served,other", [
    ("<h1>static site: deploy a folder</h1>\n", True),                    # the live answer
    ("<!DOCTYPE html>\n<html lang=en>\n  <head><title>MC</title>", False),  # the game's own page (whitespace differs)
    ("", False),                                                             # nothing to judge
])
def test_fails_before_deploy_notices_the_app_serves_another_page(served, other):
    from ghost_agent.tools import labs as LB
    local = b"<!DOCTYPE html>\n<html lang=en>\n<head><title>MC</title></head><body><canvas></canvas></body></html>"
    assert LB._served_other_page(local, served) is other


def test_fails_before_deploy_reports_serves_other(tmp_path, monkeypatch):
    from ghost_agent.tools import labs as LB
    (tmp_path / "index.html").write_text("<!DOCTYPE html><title>MC</title>")
    calls = []

    async def fake_call(context, method, path, origin=None, timeout=None, json_body=None, **kw):
        calls.append((method, path, json_body))
        return 200, {"status": 200, "body_head": "<h1>static site: deploy a folder</h1>"}
    monkeypatch.setattr(LB, "_call", fake_call)
    got = run(LB._deploy_serves_other(types.SimpleNamespace(sandbox_dir=tmp_path), "owner", "lab_d0ff41eb", tmp_path, {"member": "site", "port": 8080}))
    assert "static site: deploy a folder" in got
    assert calls == [("POST", "/v1/labs/lab_d0ff41eb/http", {"member": "site", "port": 8080, "path": "/", "method": "GET"})]
    (tmp_path / "index.html").unlink()
    assert run(LB._deploy_serves_other(types.SimpleNamespace(sandbox_dir=tmp_path), "owner", "lab_x", tmp_path, {"member": "site", "port": 8080})) == ""


# ── battery survivors (round 1) ────────────────────────────────────────────────────────────────────────────

def test_battery_g3_a_length_line_without_the_preview_block_is_not_whole():
    from ghost_agent.core.agent import _whole_preview
    assert _whole_preview("--- BROWSER RESULT ---\nOP: extract_text\nLENGTH: 361\n--- TEXT ---\nhi") is False
    assert _whole_preview("x LENGTH: 361\n--- PAGE TEXT (capped preview) ---") is False      # not at a line start
    assert _whole_preview("LENGTH: 361\n--- PAGE TEXT (capped preview) ---\nhi") is True


@pytest.mark.parametrize("text,leaks", [
    ("took 12345ms", "12345"),      # F1: a long number keeps no name tail
    ("ref A3rd", "3"),              # F3: a digit after a letter is not a name
    ("for 3Days", "3"),             # F6: the tail must end the word
])
def test_battery_mask_survivors(text, leaks):
    from ghost_agent.core.progress import mask_figures
    out = mask_figures(text)
    assert leaks not in out and "#" in out, out


def test_battery_r21_a_sub_folder_index_names_its_page():
    from ghost_agent.core.task_state import _url_names_page
    assert _url_names_page("http://localhost:8100/sub/index.html", "tests/sub/index.html") is True
    assert _url_names_page("http://localhost:8100/index.html", "tests/index.html") is False


def test_battery_r7_a_404_names_its_cause():
    from ghost_agent.core.agent import _local_load_failures
    got = _local_load_failures("  • [error] http://localhost:8100/js/player.js:0:0 — Failed to load resource: the "
                               "server responded with a status of 404 (File not found)")
    assert "answered 404 for a script it loads" in got and "file://" not in got


def test_deploy_check_reads_only_a_200_page(tmp_path, monkeypatch):
    from ghost_agent.tools import labs as LB
    (tmp_path / "index.html").write_text("<!DOCTYPE html><title>MC</title>")

    async def fake_call(context, method, path, origin=None, timeout=None, json_body=None, **kw):
        return 200, {"status": 404, "body_head": "<h1>Not Found</h1>"}
    monkeypatch.setattr(LB, "_call", fake_call)
    assert run(LB._deploy_serves_other(types.SimpleNamespace(sandbox_dir=tmp_path), "owner", "lab_x", tmp_path, {"member": "site", "port": 8080})) == ""


def test_a_collect_in_the_loops_own_row_shape_closes_the_job():
    from ghost_agent.core import agent as A
    from ghost_agent.sandbox.jobs import PROMOTED_RESULT_BANNER
    from ghost_agent.tools.outcome import ToolOutcome
    rows = [{"role": "tool", "name": "execute",
             "content": ToolOutcome(PROMOTED_RESULT_BANNER + "\n▎ promoted to background job job-19488645.")},
            {"role": "tool", "name": "run",
             "content": ToolOutcome("[run job-19488645 exited exit=0]", call_args={"action": "collect",
                                                                                   "name": "job-19488645"})}]
    assert A._open_promoted_jobs(rows[:1]) == ["job-19488645"]
    assert A._open_promoted_jobs(rows) == []


def test_r7_a_task_job_not_collected_is_recorded_for_the_owner(monkeypatch):
    """r7 M3 + m1: skipped BEFORE the defer branch, and the owner gets an activity record."""
    import ghost_agent.main as M
    from ghost_agent.core import autonomous_activity as AA
    got = []
    monkeypatch.setattr(AA, "record_scheduled_result", lambda log, **k: got.append(k))
    import ghost_agent.tools.tasks as TT
    busy = [True]
    monkeypatch.setattr(TT, "should_defer_scheduled_task", lambda c: busy[0])
    M._RESUMED_JOBS.discard("job-5072f5bb")
    M._DEFER_LOGGED.discard("job-5072f5bb")
    ctx = types.SimpleNamespace(sandbox_manager=None, activity_log=object(), llm_client=None)
    entry = {"id": "job-5072f5bb", "started_by": "sub-ptask-2a733bda084d-7976df", "state": "done", "exit_code": 0,
             "command": "python3 -u x.py"}
    # r8 M1: a turn in flight (the task's own, maybe) — wait, record nothing, log no "deferred" line
    assert run(M._resume_after_job(ctx, entry)) is False
    assert got == [] and "job-5072f5bb" not in M._RESUMED_JOBS and "job-5072f5bb" not in M._DEFER_LOGGED
    busy[0] = False
    assert run(M._resume_after_job(ctx, entry)) is False
    assert "job-5072f5bb" in M._RESUMED_JOBS
    assert len(got) == 1 and "ask me to collect it" in got[0]["content"] and "exit 0" in got[0]["content"]
    assert got[0]["ok"] is True
    M._RESUMED_JOBS.discard("job-5072f5bb")
    run(M._resume_after_job(ctx, dict(entry, exit_code=1)))
    assert got[1]["ok"] is False                                               # r8 m5


def test_deploy_check_never_follows_a_link(tmp_path, monkeypatch):
    from ghost_agent.tools import labs as LB
    (tmp_path / "real.html").write_text("<!DOCTYPE html><title>MC</title>")
    (tmp_path / "index.html").symlink_to(tmp_path / "real.html")

    async def fake_call(context, method, path, origin=None, timeout=None, json_body=None, **kw):
        return 200, {"status": 200, "body_head": "<h1>other</h1>"}
    monkeypatch.setattr(LB, "_call", fake_call)
    ctx = types.SimpleNamespace(sandbox_dir=tmp_path)
    assert run(LB._deploy_serves_other(ctx, "owner", "lab_x", tmp_path, {"member": "site", "port": 8080})) == ""


def test_r8_only_a_collect_that_read_the_job_closes_it():
    from ghost_agent.core import agent as A
    from ghost_agent.sandbox.jobs import PROMOTED_RESULT_BANNER
    from ghost_agent.tools.outcome import OutcomeStatus, ToolOutcome
    prom = {"role": "tool", "name": "execute",
            "content": ToolOutcome(PROMOTED_RESULT_BANNER + "\n▎ promoted to background job job-4ad342c5.")}
    early = {"role": "tool", "name": "run", "content": ToolOutcome(
        "[run job-4ad342c5 — running] no result yet", status=OutcomeStatus.UNRESOLVED,
        call_args={"action": "collect", "name": "job-4ad342c5"})}
    assert A._open_promoted_jobs([prom, early]) == ["job-4ad342c5"]                # M2: still open
    alias = {"role": "tool", "name": "jobs", "content": ToolOutcome(
        "done", call_args={"action": "collect", "job_id": "job-4ad342c5"})}
    log = {"role": "tool", "name": "file_system", "content": ToolOutcome(
        "…", call_args={"operation": "read", "path": "projects/83d924df79c2/.jobs/job-4ad342c5.log"})}
    other = {"role": "tool", "name": "file_system", "content": ToolOutcome(
        "…", call_args={"operation": "read", "path": "notes/job-4ad342c5.log"})}
    assert A._open_promoted_jobs([prom, alias]) == []
    # r9: a peek at the live log never closes it; nor any other file read
    assert A._open_promoted_jobs([prom, log]) == ["job-4ad342c5"]
    assert A._open_promoted_jobs([prom, other]) == ["job-4ad342c5"]
    # r9: the alias's other spellings; a refused collect read nothing; an unknown exit still read it
    syn = {"role": "tool", "name": "jobs", "content": ToolOutcome("…", call_args={"operation": "result",
                                                                               "id": "job-4ad342c5"})}
    assert A._open_promoted_jobs([prom, syn]) == []
    refused = {"role": "tool", "name": "run", "content": ToolOutcome(
        "no", status=OutcomeStatus.REJECTED, call_args={"action": "collect", "name": "job-4ad342c5"})}
    assert A._open_promoted_jobs([prom, refused]) == ["job-4ad342c5"]
    unk = {"role": "tool", "name": "run", "content": ToolOutcome(
        "out…", status=OutcomeStatus.UNRESOLVED, reason_code="run_exit_unknown",
        call_args={"action": "collect", "name": "job-4ad342c5"})}
    assert A._open_promoted_jobs([prom, unk]) == []


def test_r9_a_job_whose_task_turn_still_runs_waits(monkeypatch):
    """r9 MAJOR: idle autopilot holds no foreground request — the running task turn itself is asked."""
    import ghost_agent.main as M
    import ghost_agent.tools.tasks as TT
    from ghost_agent.core import autonomous_activity as AA
    from ghost_agent.core import project_turns as PT
    got = []
    monkeypatch.setattr(AA, "record_scheduled_result", lambda log, **k: got.append(k))
    monkeypatch.setattr(TT, "should_defer_scheduled_task", lambda c: False)
    rid = "sub-ptask-2a733bda084d-aaaaaa"
    entry = {"id": "job-0000aaaa", "started_by": rid, "state": "done", "exit_code": 0, "command": "x"}
    M._RESUMED_JOBS.discard("job-0000aaaa")
    ctx = types.SimpleNamespace(sandbox_manager=None, activity_log=object(), llm_client=None)
    PT.RUNNING_TASK_TURNS.add(rid)
    try:
        assert run(M._resume_after_job(ctx, entry)) is False
        assert got == [] and "job-0000aaaa" not in M._RESUMED_JOBS
    finally:
        PT.RUNNING_TASK_TURNS.discard(rid)
    run(M._resume_after_job(ctx, entry))
    assert len(got) == 1 and "job-0000aaaa" in M._RESUMED_JOBS


def test_r10_unreachable_reads_nothing_and_actions_are_case_free():
    from ghost_agent.core import agent as A
    from ghost_agent.sandbox.jobs import PROMOTED_RESULT_BANNER
    from ghost_agent.tools.outcome import OutcomeStatus, ToolOutcome
    prom = {"role": "tool", "name": "execute",
            "content": ToolOutcome(PROMOTED_RESULT_BANNER + "\n▎ promoted to background job job-abc12345.")}
    unr = {"role": "tool", "name": "run", "content": ToolOutcome(
        "x", status=OutcomeStatus.UNRESOLVED, reason_code="run_unreachable",
        call_args={"action": "collect", "name": "job-abc12345"})}
    up = {"role": "tool", "name": "run", "content": ToolOutcome("out", call_args={"action": "Collect",
                                                                               "name": "job-abc12345"})}
    assert A._open_promoted_jobs([prom, unr]) == ["job-abc12345"]
    assert A._open_promoted_jobs([prom, up]) == []


def test_battery_m4_the_landed_line_shows_the_read_exit(monkeypatch):
    import ghost_agent.main as M

    async def reading(entry, sup):
        return 1
    monkeypatch.setattr(M, "_job_exit_reading", reading)
    line = run(M._landed_job_line({"id": "job-4ad342c5", "state": "done", "exit_code": 0, "command": "bash c.sh"}, None))
    assert line.startswith("job-4ad342c5 done (exit 1) — bash c.sh")



def test_4xo_probe89_a_file_servers_url_starts_at_the_folder_it_serves(tmp_path, monkeypatch):
    """§4XO probe 89: `http.server --directory probe_mod` from /workspace — the check loaded /probe_mod/index.html."""
    from ghost_agent.core.agent import GhostAgent
    from ghost_agent.sandbox import services as S
    from ghost_agent.sandbox.services import file_server_root
    assert file_server_root("python3 -m http.server 8101 --directory probe_mod", "/workspace") == "/workspace/probe_mod"
    assert file_server_root("python3 -m http.server -d 'site'", "/workspace") == "/workspace/site"
    assert file_server_root("cd web && python3 -m http.server", "/workspace") == "/workspace/web"
    assert file_server_root("php -S 0.0.0.0:8000 -t pub", "/workspace/p") == "/workspace/p/pub"
    assert file_server_root("python3 app.py", "/workspace/p") == "/workspace/p"
    assert file_server_root("python3 -m http.server -d $DIR", "/workspace") == "/workspace"
    entries = [{"port": 8101, "workdir": "/workspace", "command": "python3 -m http.server 8101 --directory probe_mod"}]
    sup = types.SimpleNamespace(list_entries=lambda: entries)
    monkeypatch.setattr(S, "get_service_supervisor", lambda mgr: sup)
    fake = types.SimpleNamespace(context=types.SimpleNamespace(sandbox_manager=None),
                                 _service_entry_reachable=lambda s, e, p: True)
    (tmp_path / "probe_mod").mkdir()
    url = GhostAgent._service_url_for_page(fake, tmp_path / "probe_mod" / "index.html", tmp_path)
    assert url == "http://127.0.0.1:8101/index.html"
    assert GhostAgent._service_url_for_page(fake, tmp_path / "other" / "index.html", tmp_path) is None


def test_4xo_r12_the_root_is_read_from_the_file_servers_own_segment():
    from ghost_agent.sandbox.services import file_server_root as F
    W = "/workspace/projects/p1"
    assert F("cd www && python3 -m http.server 8000 -d dist", W) == W + "/www/dist"
    assert F("python3 -m http.server 8000 & tail -d x", W) == W
    assert F("python3 -m http.server 8000 && grep -d skip x", W) == W
    assert F("python3 -m http.server 8000; cd /tmp && ls -d foo", W) == W
    assert F("cd www; python3 -m http.server", W) == W + "/www"
    assert F("cd backend && node server.js", W) == W
    assert F("python3 -m http.server --directory=pub", W) == W + "/pub"
    assert F("python3 -m http.server -d /srv/www", W) == "/srv/www"
    assert F("cd $X && python3 -m http.server", W) == W


def test_4xo_wrapped_lines_abbreviations_and_acronyms_make_whole_rules():
    """§4XO (Minecraft spec 12-13): a hard-wrapped spec stored six half-sentences as owner rules."""
    from ghost_agent.utils.constraints import extract_constraints as E
    spec = ("- Scattered on grass with a minimum spacing; trunk 4–6 blocks of wood, a rounded leaf canopy; never floating or\n"
            "  overlapping each other.\n"
            "- index.html (full-page canvas, minimal UI: crosshair, hotbar, FPS/position readout), css/style.css (full-screen,\n"
            "  no scrollbars), JS as ES modules under js/ (e.g. main.js, textures.js).\n")
    assert E(spec) == ["never floating or overlapping each other"]
    # a list keeps its breaks: short lines, headings and marker lines are separate clauses
    assert E("Controls\nWASD: Movement\nDon't use jQuery\nnever add ads") == ["Don't use jQuery", "never add ads"]
    # a sentence-ending line is not joined to the next
    assert E("Build the shop page for my site today please.\nnever use inline styles") == ["never use inline styles"]
    # real shouting still counts; e.g. no longer ends a clause
    assert E("Keep it SIMPLE (e.g. one file)") == ["Keep it SIMPLE (e.g. one file)"]


def test_4xo_r13_joined_rules_keep_their_trigger_and_every_line_joins():
    from ghost_agent.utils.constraints import _clauses, extract_constraints as E
    para = ("The inventory screen should show every slot of the player bag in a grid\n"
            "with the hotbar pinned along the bottom edge and the crafting area on\n"
            "the right side of the panel and the tooltip must never cover the cursor.")
    (rule,) = E(para)
    assert "never cover the cursor" in rule and len(rule) <= 160
    ind = ("  - The blocks must snap to the grid and stay aligned always\n"
           "    never floating or overlapping each other in the world\n"
           "    or clipping through the terrain mesh when placed fast")
    assert _clauses(ind)[-1] == ("never floating or overlapping each other in the world or clipping through the "
                                 "terrain mesh when placed fast")      # r14: a line with its own rule word starts a rule
    assert _clauses("## Rules for the inventory and crafting system screens\nnever use canvas") == [
        "## Rules for the inventory and crafting system screens", "never use canvas"]
    assert E("Support PNG, JPG, GIF etc. Never upload images to a CDN.") == ["Never upload images to a CDN"]
    assert len(_clauses("The page for the shop has to load in under a second.   \nnever use jquery")) == 2


def test_4xo_r14_one_rule_per_line_and_every_rule_of_a_long_clause_survive():
    import unicodedata
    from ghost_agent.utils.constraints import extract_constraints as E
    slack = ("don't use jquery for any of the inventory screen code at all\n"
             "keep the hotbar visible along the bottom edge at all times\n"
             "write the save format as json in local storage for the game\n"
             "never use canvas or webgl for the inventory layer")
    got = E(slack)
    assert any("don't use jquery" in c for c in got) and any(c.startswith("never use canvas") for c in got)
    long1 = ("Do not use jquery for the inventory screen, the hotbar along the bottom edge or the crafting panel "
             "on the right side of the screen and also the crafting grid and never use canvas for any of it")
    got = " | ".join(E(long1))
    assert "Do not use jquery" in got and "never use canvas" in got and all(len(c) <= 160 for c in E(long1))
    two = ("Do not use jquery anywhere in the inventory screen code and keep the hotbar visible along the bottom edge "
           "at all times and also the crafting grid and never use canvas")
    assert any("never use canvas" in c for c in E(two))
    nfd = unicodedata.normalize("NFD", "άέήίόύώ " * 20 + "μην τρέξεις το script στο prod")
    assert any("μην" in unicodedata.normalize("NFC", c) for c in E(nfd))


def test_4xo_a_narrative_is_shown_on_a_project_turn_only_when_written_from_that_project(tmp_path):
    """§4XO step 2 (req ca7bdd5e): a narrative with no project path described a DELETED project's check runs and
    background job to a new project's first turn — "this seems contradictory — probably from a previous state"."""
    import asyncio
    from ghost_agent.workspace.narrative import WorkspaceNarrative
    from ghost_agent.workspace.recognition import build_workspace_prefix
    text = "I tried a loop over tests/check_page.py … promoted to background job job-19488645."
    assert "job-19488645" not in build_workspace_prefix(activity=None, state=None, narrative=text,
                                                         narrative_scope=None, active_project_id="c4b68c713332")
    assert "job-19488645" not in build_workspace_prefix(activity=None, state=None, narrative=text,
                                                         narrative_scope=["b17e8cc11b44"],
                                                         active_project_id="c4b68c713332")
    assert "job-19488645" not in build_workspace_prefix(activity=None, state=None, narrative=text,
                                                         narrative_scope=["", ""],
                                                         active_project_id="c4b68c713332")
    assert "job-19488645" not in build_workspace_prefix(activity=None, state=None, narrative=text,
                                                         narrative_scope=["c4b68c713332", "b17e8cc11b44"],
                                                         active_project_id="c4b68c713332")
    # review: most events carry no project id — this project's own narrative with them still shows
    assert "job-19488645" in build_workspace_prefix(activity=None, state=None, narrative=text,
                                                     narrative_scope=["c4b68c713332", ""],
                                                     active_project_id="c4b68c713332")
    assert "job-19488645" in build_workspace_prefix(activity=None, state=None, narrative=text,
                                                     narrative_scope=["c4b68c713332"],
                                                     active_project_id="c4b68c713332")
    assert "job-19488645" in build_workspace_prefix(activity=None, state=None, narrative=text,
                                                     narrative_scope=None, active_project_id=None)
    # the scope is recorded with each regeneration, from the events it summarised
    ev = types.SimpleNamespace(kind="command", summary="ran check", project_id="c4b68c713332", payload={})
    act = types.SimpleNamespace(recent=lambda limit: [ev])
    st = types.SimpleNamespace(tracked_files=lambda: [])
    n = WorkspaceNarrative(tmp_path)
    assert n.scope() is None
    asyncio.run(n.regenerate(activity=act, state=st))
    assert n.scope() == ["c4b68c713332"]


def test_4xo_a_test_script_that_loads_the_page_over_its_own_server_runs_the_page():
    """§4XO step 2 task 1: `python3 tests/check_page.py skeleton` started a server and loaded
    `page.goto(f"http://127.0.0.1:{port}/index.html")`; the file:// page check had booked index.html / main.js
    FAILED (a module page never runs from disk) and the passing run did not clear it — a forced repair round."""
    from ghost_agent.core import code_claims as cc
    html = '<!DOCTYPE html><html><body><script type="module" src="js/main.js"></script></body></html>'
    script = ('from playwright.sync_api import sync_playwright\nport = 4\n'
              'def check(page):\n    page.goto(f"http://127.0.0.1:{port}/index.html")\n')
    fail = ("\n\n[PAGE CHECK] ✗ 'index.html' FAILS on load (an uncaught exception, or its own files did not "
            "load) — the page is broken; fix this before anything else. Ran: index.html, main.js.")
    def rows(exit_code, goto=True):
        return [
            {"name": "file_system", "args": {"operation": "write", "path": "index.html", "content": html},
             "content": "SUCCESS: Wrote 90 chars to 'index.html'."},
            {"name": "file_system", "args": {"operation": "write", "path": "js/main.js", "content": "export const a = 1;"},
             "content": "SUCCESS: Wrote 19 chars to 'js/main.js'." + fail},
            {"name": "file_system", "args": {"operation": "write", "path": "tests/check_page.py",
                                             "content": script if goto else "print('ok')\n"},
             "content": "SUCCESS: Wrote 120 chars to 'tests/check_page.py'."},
            {"name": "execute", "args": {"command": "python3 tests/check_page.py skeleton"},
             "content": f"--- COMMAND RESULT ---\nEXIT CODE: {exit_code}\nSTDOUT/STDERR:\nCHECK\n"},
        ]
    assert cc._unbacked(rows(0)) == ([], [], [])
    _never, failed, _c = cc._unbacked(rows(1))
    assert "js/main.js" in failed                                # a failing run stays a failure
    _never, failed, _c = cc._unbacked(rows(0, goto=False))
    assert "js/main.js" in failed                                # a script that loads no page runs none
    # review: a checker with one goto per feature ran ONE feature — it credits no page
    two = rows(0)
    two[2]["args"]["content"] = script + '    page.goto(f"http://127.0.0.1:{port}/ui.html")\n'
    _never, failed, _c = cc._unbacked(two)
    assert "js/main.js" in failed
    # review: a commented-out goto is no load
    com = rows(0)
    com[2]["args"]["content"] = '# page.goto("http://127.0.0.1:4/index.html")\nprint(1)\n'
    _never, failed, _c = cc._unbacked(com)
    assert "js/main.js" in failed
    # review r2: a trailing comment / a docstring example is no load; one page with a query string is one target
    for body in ('print(1)  # page.goto("http://127.0.0.1:4/index.html")\n',
                 'def f():\n    """page.goto("http://127.0.0.1:4/index.html")"""\n    print(1)\n'):
        tc = rows(0)
        tc[2]["args"]["content"] = body
        _never, failed, _c = cc._unbacked(tc)
        assert "js/main.js" in failed, body
    q = rows(0)
    q[2]["args"]["content"] = script + '    page.goto(f"http://127.0.0.1:{port}/index.html?seed=2")\n'
    assert cc._unbacked(q) == ([], [], [])
    # review: `pytest -q` collects test_*.py — it never ran tests/check_page.py, whose goto must not credit
    pt = rows(0)
    pt[3]["args"]["command"] = "pytest -q"
    pt[3]["content"] = "--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\n3 passed\n"
    _never, failed, _c = cc._unbacked(pt)
    assert "js/main.js" in failed


def test_4xo_a_task_turn_that_closed_its_task_is_told_the_run_starts_the_next(tmp_path):
    """§4XO step 2 task 1: the owner-turn rule ("if the user asked for more than that one task, go on") had the
    task turn weigh the owner's "proceed with all tasks" against "the next task is not yours"."""
    from ghost_agent.core.planning import ProjectPlan
    from ghost_agent.core.prompts import build_project_briefing
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")
    pid = store.create_project("Voxel", goal="a game")
    plan = ProjectPlan(store, pid)
    plan.add_task("task one")
    plan.add_task("task two")
    owner = build_project_briefing(store, pid, suppress_next_task=True)
    task = build_project_briefing(store, pid, suppress_next_task=True, task_turn=True)
    assert "If the user asked for more" in owner and "NEXT TASK" in owner
    assert "If the user asked for more" not in task and "NEXT TASK:" not in task
    assert "Do not start the next task" in task and "the project's run or the owner starts it" in task
    assert "NEXT TASK:" in build_project_briefing(store, pid, task_turn=True)   # no close yet: unchanged


def test_4xo_a_module_page_refused_from_disk_is_untested_not_broken():
    """§4XO step 2: "the page is broken; fix this before anything else" on every write of every task for a page
    meant to be served; it says what it is, and (run 1) the claim ledger books it as no run at all."""
    from ghost_agent.core import page_check as pc
    refusal = ("• [error] Access to script at 'file:///w/js/main.js' from origin 'null' has been blocked by CORS "
               "policy\nA page opened from disk (file://) cannot load ES modules")
    note = pc.note_for(("index.html", refusal), True, ["index.html", "main.js"])
    assert "did not run from disk" in note and "broken; fix this" not in note
    # §4XO run 1: no verdict — the page stays "never run" (the gate still asks for a real run), not FAILED
    assert pc.checks_in(note) == []
    for other in ("\n• [error] js/x.js — net::ERR_FILE_NOT_FOUND", "\nUNCAUGHT JS EXCEPTIONS:\nTypeError: x"):
        assert "FAILS on load" in pc.note_for(("index.html", refusal + other), True, ["index.html"])
    # review: an HTTP load's MIME failure is real breakage; a full (cut at 6) block may hide a missing file
    mime = ("• [error] Failed to load module script: Expected a JavaScript module script but the server "
            "responded with a MIME type of \"text/html\".")
    assert "FAILS on load" in pc.note_for(("index.html", mime), True, ["index.html"])
    six = "\n".join([refusal.splitlines()[0]] * 6)
    assert "FAILS on load" in pc.note_for(("index.html", six), True, ["index.html"])


def test_4xo_a_close_of_the_next_task_after_this_turns_task_closed_says_the_turn_is_over():
    """§4XO step 2 task 9: the ui task closed, then 6 closes of the NEXT task were refused with "this turn does ONE
    task. Do the task and close it" — the model read "now it is this turn's task" each time, until the breaker."""
    import types
    from ghost_agent.core import project_turns as PT
    cls = [getattr(PT, n) for n in dir(PT) if n.endswith("TurnWatch")][0]
    watch = cls.__new__(cls)
    watch.project_id, watch.task_id = "aaaaaaaaaaaa", "bbbbbbbbbbbb"
    watch._own = lambda i: str(i) == "bbbbbbbbbbbb"
    rows = {"bbbbbbbbbbbb": {"status": "DONE"}}
    watch.store = types.SimpleNamespace(get_task=lambda t: rows.get(t))
    out = watch.scope_refusal("task_update", {"task_id": "cccccccccccc", "status": "DONE"})
    assert out.reason_code == "task_turn_scope"
    assert "already CLOSED" in str(out) and "Report what you did and stop" in str(out)
    rows["bbbbbbbbbbbb"]["status"] = "IN_PROGRESS"
    out = watch.scope_refusal("task_update", {"task_id": "cccccccccccc", "status": "DONE"})
    assert "already CLOSED" not in str(out) and "Do the task and close it" in str(out) and "[bbbbbbbbbbbb]" in str(out)


def _w(path, content):
    return {"name": "file_system", "args": {"operation": "write", "path": path, "content": content},
            "content": f"SUCCESS: Wrote {len(content)} chars to '{path}'."}


def _x(cmd, code=0):
    return {"name": "execute", "args": {"command": cmd},
            "content": f"--- COMMAND RESULT ---\nEXIT CODE: {code}\nSTDOUT/STDERR:\nok\n"}


def test_4xo_a_whole_file_read_gives_the_text_of_a_checker_this_request_only_edited():
    """§4XO step 2 task 4: check_page.py was read, edited and run (`… terrain`, exit 0); its page load was never
    seen because the request had not WRITTEN it — terrain.js / main.js stayed FAILED from the file:// page check."""
    from ghost_agent.core import code_claims as cc
    html = '<script type="module" src="js/main.js"></script>'
    fail = ("\n\n[PAGE CHECK] ✗ 'index.html' FAILS on load (an uncaught exception, or its own files did not "
            "load) — the page is broken; fix this before anything else. Ran: index.html, main.js.")
    script = 'def run(page, port):\n    page.goto(f"http://127.0.0.1:{port}/index.html")\n'
    read = {"name": "file_system", "args": {"operation": "read", "path": "tests/check_page.py"},
            "content": "--- tests/check_page.py CONTENTS ---\n" + script}
    edit = {"name": "file_system", "args": {"operation": "edit", "path": "tests/check_page.py",
                                            "old_string": "def run", "new_string": "def run_all"},
            "content": "SUCCESS: edited — replaced 1 occurrence"}
    main = _w("js/main.js", "export const a = 1;")
    main["content"] += fail
    rows = [_w("index.html", html), main, read, edit, _x("python3 tests/check_page.py terrain")]
    assert cc._unbacked(rows) == ([], [], [])
    ranged = dict(read, args={"operation": "read", "path": "tests/check_page.py", "start_line": 1, "end_line": 2})
    assert "js/main.js" in cc._unbacked([rows[0], rows[1], ranged, edit, rows[4]])[1]   # a part is not the text
    assert "js/main.js" in cc._unbacked([rows[0], rows[1], edit, rows[4]])[1]           # never read: unknown


def test_4xo_a_node_loader_runs_and_so_does_the_file_it_resolves_to():
    """§4XO step 2 task 4: `node --experimental-loader ./tests/three-loader.mjs tests/check_terrain.mjs` (exit 0)
    left the loader and its stub "never run"."""
    from ghost_agent.core import code_claims as cc
    loader = ("export function resolve(s, c, next) {\n  if (s === 'three') return {url: new URL('./three-stub.mjs', "
              "import.meta.url).href, shortCircuit: true};\n  return next(s, c);\n}\n")
    rows = [_w("js/terrain.js", "export const t = 1;"),
            _w("tests/check_terrain.mjs", "import { t } from '../js/terrain.js';\nconsole.log(t);\n"),
            _w("tests/three-stub.mjs", "export const Mesh = class {};"),
            _w("tests/three-loader.mjs", loader)]
    cmd = "node --experimental-loader ./tests/three-loader.mjs tests/check_terrain.mjs"
    assert cc._unbacked(rows + [_x(cmd)]) == ([], [], [])
    assert cc._unbacked(rows + [_x(cmd.replace("--experimental-loader ", "--experimental-loader="))]) == ([], [], [])
    _n, failed, _c = cc._unbacked(rows + [_x(cmd, 1)])
    assert "tests/three-loader.mjs" in failed and "tests/three-stub.mjs" in failed
    never, _f, _c = cc._unbacked(rows + [_x("node tests/check_terrain.mjs")])
    assert "tests/three-loader.mjs" in never                                 # not given to node: not run
    # a node test that does not import the module does not run it; a commented import is no import
    lone = [_w("js/terrain.js", "export const t = 1;"),
            _w("tests/check_other.mjs", "/*\nimport { t } from '../js/terrain.js';\n*/\nconsole.log(1);\n")]
    assert "js/terrain.js" in cc._unbacked(lone + [_x("node tests/check_other.mjs")])[0]


def test_4xo_a_never_run_scratch_file_is_not_the_claim_when_the_project_files_are_backed():
    """§4XO step 2 task 4: `cat > /tmp/dbg.mjs …; cp /tmp/dbg.mjs dbg.mjs && node dbg.mjs` — the scratch copy
    alone stayed "never run" on a fully tested task."""
    from ghost_agent.core import code_claims as cc
    rows = [_w("js/terrain.js", "export const t = 1;"), _w("/tmp/dbg.mjs", "console.log(1)"),
            _x("node js/terrain.js")]
    assert cc._unbacked(rows) == ([], [], [])
    assert cc._unbacked([_w("/tmp/dbg.mjs", "console.log(1)")])[0] == ["/tmp/dbg.mjs"]   # only scratch: it counts


@pytest.mark.asyncio
async def test_4xo_a_short_request_in_a_project_takes_the_projects_title_as_its_topic():
    """§4XO step 3: "deploy it" was stored as "delete task — deploy it" — the topic came from the previous owner
    message ("delete task 11", an hour back) although the work was the active project's."""
    from unittest.mock import MagicMock
    from tests.helpers import make_agent, make_context
    em = MagicMock(record_episode=MagicMock(return_value=1))
    agent = make_agent(make_context(episodic_memory=em))
    agent._active_project_title = lambda request_text="", project_id=None: "Minecraft-Style 3D Voxel Game"
    history = [{"role": "user", "content": "Create a new project: a 3D voxel game in the browser, plan first"},
               {"role": "user", "content": "delete task 11"},
               {"role": "user", "content": "deploy it"}]
    await agent._record_episode_safe("deploy it", [{"name": "lab", "content": "ok"}], "Live.",
                                     history=history, project_id="c4b68c713332")
    assert em.record_episode.call_args.kwargs["topic"] == "Minecraft-Style 3D Voxel Game"


def test_4xo_a_short_command_is_never_the_topic_of_a_later_go_ahead():
    from ghost_agent.core.episode_facts import prior_owner_topic
    hist = [{"role": "user", "content": "Build the weather dashboard for Patras with hourly charts"},
            {"role": "user", "content": "delete task 11"},
            {"role": "user", "content": "deploy it"}]
    topic = prior_owner_topic(hist, "deploy it")
    assert "delete" not in topic and "weather" in topic


def test_4xo_a_prefixed_id_survives_the_progress_line_mask():
    """§4XO repeat run (req 227a80fe): "destroyed its associated lab lab_#f#c"."""
    from ghost_agent.core.progress import mask_figures
    assert mask_figures("destroyed lab lab_942f554c.") == "destroyed lab lab_942f554c."
    assert mask_figures("job job-19488645 ended") == "job job-19488645 ended"
    assert mask_figures("backup bk_bfa4a7a20d kept") == "backup bk_bfa4a7a20d kept"
    assert mask_figures("IBAN gr_12345678 paid 1500") == "IBAN gr_# paid #"        # a figure stays a figure


def test_4xo_a_deliverable_is_relative_to_the_projects_own_folder():
    """§4XO repeat run (req 72a11e3a): the plan, made before the project existed, guessed its folder — every task
    read "→ projects/voxel-game/js/ui.js" while the project is projects/ef3817998d45/."""
    from ghost_agent.core.task_kind import with_deliverable
    from ghost_agent.core.task_deliverable import declared_deliverable
    assert declared_deliverable(with_deliverable("UI", "projects/voxel-game/js/ui.js")) == "js/ui.js"
    assert declared_deliverable(with_deliverable("UI", "/workspace/projects/voxel-game/index.html")) == "index.html"
    assert declared_deliverable(with_deliverable("UI", "docs/projects/x.md")) == "docs/projects/x.md"
    assert declared_deliverable(with_deliverable("UI", "projects/README.md")) == "projects/README.md"


def test_4xo_only_a_rule_kept_word_for_word_is_not_stored_again():
    """§5AT r2 (decided): only a rule repeated word for word is dropped. §4XO dropped these two clauses beside the
    model's whole rules that contain them; the word rule that did it lost the owner's real rules, twice."""
    from ghost_agent.tools.projects import _rule_already_kept
    kept = ["Trees scattered on grass with minimum spacing, never floating or overlapping each other",
            "Right click places the selected block on the targeted face, never inside the player"]
    assert not _rule_already_kept("never floating or overlapping each other", kept)
    assert not _rule_already_kept("the selected block on the targeted face (never inside the player)", kept)
    assert _rule_already_kept(kept[1].upper() + ".", kept)
    assert not _rule_already_kept("never use more than 4 chunks", kept)
    assert not _rule_already_kept("never floating", ["Trees never overlap"])   # words split over rules: not one rule


def test_4xo_a_bullet_rule_keeps_its_section_heading():
    """§4XO repeat run (req 64c5bfb4): "never floating or overlapping each other" was stored with no subject."""
    from ghost_agent.utils.constraints import extract_constraints as E
    spec = ("Trees\n- Scattered on grass with a minimum spacing; never floating or overlapping each other.\n\n"
            "Blocks\n- Left click breaks it; right click places\n  the selected block (never inside the player).\n")
    assert E(spec) == ["Trees: never floating or overlapping each other",
                       "Blocks: the selected block (never inside the player)"]
    # outside a bullet list nothing is prefixed; a capitalised item is a whole sentence
    assert E("Controls\nnever add ads") == ["never add ads"]
    assert E("Rules\n- Never add ads") == ["- Never add ads"]
    assert E("Do this.\n- Keep it small; never add ads") == ["never add ads"]  # a sentence is no heading


def test_4xo_a_reworded_rule_is_stored_beside_the_models():
    """§4XO repeat run (req b8be3b8f): the model reworded the rules. §5AT r2 (decided): the owner's own words are
    then kept too — a rule stored twice costs a line, a wrong "copy" loses the owner's instruction."""
    from ghost_agent.tools.projects import _rule_already_kept as K
    kept = ["Trees never floating and never overlapping each other.",
            "Placed block goes on the targeted face and never inside the player."]
    assert not K("Trees: never floating or overlapping each other", kept)
    # §5AT (D-M4): this line asserted the DEFECT ("1 of 7 missing" = a copy). One missing word is a different rule
    # ("main branch" / "release branch"); a rule stored twice is the cheaper mistake.
    assert not K("Blocks: the selected block on the targeted face (never inside the player)", kept)
    assert not K("Blocks: the placed block on the targeted face (never inside the player)", kept)
    assert not K("Blocks: the selected block on the hotbar (never inside the player)", kept)    # 2 of 7 missing
    assert not K("never use react", ["never use jquery"])                    # a short clause needs every word
    assert not K("Trees: never use more than 4 leaves", kept)


def test_4xo_a_task_turns_own_prompt_is_not_the_owners_rules():
    """§4XO repeat run (req d5e1ad51): 6 of 9 "OWNER'S RULES" in a task turn were pieces of the agent's task prompt."""
    from types import SimpleNamespace
    from ghost_agent.core.agent import request_rules
    prompt = ("PROJECT TASK — project 'Voxel' (b5219b86be88), task 9fad7819\nTASK: Scaffold index.html\n"
              "Do this ONE task now. Nobody is present: do not ask questions.")
    assert request_rules(SimpleNamespace(turn_origin_label="ptask"), prompt) == []
    assert request_rules(SimpleNamespace(turn_origin_label="leaf"), prompt) == []
    assert request_rules(SimpleNamespace(turn_origin_label="user"), "never use jquery") == ["never use jquery"]


def test_4xo_inline_node_module_code_runs_what_it_imports():
    """§4XO final run, task 2: `node --input-type=module -e "<multi-line import …from './js/noise.js'>"` passed
    ("ALL 8 CHECKS PASSED") and the ledger still said noise.js never ran — a long option before `-e` broke the
    multi-line join, and inline JS imports were never credited."""
    from ghost_agent.core.code_claims import unbacked_code_writes as U
    w = {"name": "file_system", "args": {"operation": "write", "path": "js/noise.js", "content": "export const a=1;"},
         "content": "SUCCESS: Wrote 17 chars to 'js/noise.js'. Script-side path (from sandbox cwd): 'js/noise.js'."}
    body = "\nimport { a } from './js/noise.js';\nlet pass = 0;\nif (a) { pass++; }\nconsole.log('ok');\n"
    ok = "--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\nok"
    for cmd in (f'node --input-type=module -e "{body}"', "node -e '" + body.replace("'", '"') + "'", f'node --eval "{body}"',
                "node -e \"const m = require('./js/noise.js'); console.log(m)\"",
                "node --input-type=module -e \"const m = await import('./js/noise.js');\""):
        run = {"name": "execute", "args": {"command": cmd}, "content": ok}
        assert U([w, run]) == ([], []), cmd
    # a name in a string or a comment is no import; python -c imports stay Python's
    for cmd in ("node -e \"console.log('./js/noise.js')\"", 'node -e "// import x from \'./js/noise.js\'\n1"',
                'node --input-type=module -e "/*\nimport x from \'./js/noise.js\'\n*/\n1"'):
        assert U([w, {"name": "execute", "args": {"command": cmd}, "content": ok}])[0] == ["js/noise.js"], cmd


def test_4xo_a_disk_refusal_is_logged_as_one(monkeypatch):
    """§4XO final run: the page-check LOG said "throws on load" while the model's note said "did not run from disk"."""
    from ghost_agent.core import page_check as pc
    refusal = ("• [error] p/index.html:1:1 — Access to script at 'file:///w/js/main.js' from origin 'null' has been "
               "blocked by CORS policy: Cross origin requests are only supported for protocol schemes: http, https.")
    assert pc._only_disk_module_refusal(refusal)
    assert pc.log_line("p/index.html", refusal, 2) == (
        "'p/index.html' did not run from disk (ES modules need a server) — ran 2 file(s)", "INFO")
    assert pc.log_line("p/index.html", "UNCAUGHT JS EXCEPTIONS (1)\n  • boom", 1) == (
        "'p/index.html' throws on load — ran 1 file(s)", "WARNING")
    assert pc.log_line("p/index.html", "", 3) == ("'p/index.html' loaded clean — ran 3 file(s)", "INFO")


def test_4xo_an_unclosed_task_stop_says_when_to_finish_it_and_when_to_wait():
    """§4XO final run (req c02a70d1): the generic "report … then wait" contradicted the owner's "proceed with all
    tasks"; the model quoted it and overrode it."""
    from types import SimpleNamespace
    from ghost_agent.tools.projects import _advance_batch_instruction
    b = SimpleNamespace(stop_reason="task_unclosed", advanced=[{"task_id": "t6", "status": "DONE"}], count=2, ran=2,
                        not_run=[], held=[], gated=[], detail="")
    text = _advance_batch_instruction(b, 10)
    assert "If the user asked for the whole project, finish THAT task now" in text
    assert "call autoadvance again for the rest" in text and "Otherwise tell the user what is left" in text
    assert "then wait for their next direction" not in text


def test_4xo_the_project_guidance_says_when_autoadvance_is_the_way(tmp_path):
    """§4XO: "on a big project prefer autoadvance" never said what big is; the thinking argued it both ways."""
    from ghost_agent.core.planning import ProjectPlan
    from ghost_agent.core.prompts import build_project_briefing
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")
    pid = store.create_project("Voxel", goal="a game")
    plan = ProjectPlan(store, pid)
    plan.add_task("one")
    plan.add_task("two")
    text = " ".join(build_project_briefing(store, pid).split())
    assert "Three or more asked-for tasks: autoadvance" in text and "one or two: do them yourself" in text
    assert "the call returns when the run stops, with every task's result" in text
    assert "on a big project" not in text


def _4xo_r1_tools(script_nav: str, run_ok: bool = True):
    from ghost_agent.core import page_check as pc
    disk = (pc._FROM_DISK_LINE.format(pages="projects/a1b2c3d4e5f6/index.html", names="index.html, main.js")
            + "\nLOCAL FILES THAT DID NOT LOAD — the page's code never ran:\n• [error] a1b2c3d4e5f6/index.html:1:1 — Access to "
              "script at 'file:///workspace/projects/a1b2c3d4e5f6/js/main.js' from origin 'null' has been blocked by CORS policy")
    w = lambda p, n: (f"SUCCESS: Wrote {n} chars to '{p}'. Script-side path (from sandbox cwd): '{p}'.")
    script = ("import sys\nfrom playwright.sync_api import sync_playwright\n"
              f"{script_nav}\n")
    return [
        {"name": "file_system", "args": {"operation": "write", "path": "index.html", "content": '<script type="module" src="js/main.js"></script>'},
         "content": w("index.html", 48)},
        {"name": "file_system", "args": {"operation": "write", "path": "js/main.js", "content": "import * as T from 'three';"},
         "content": w("js/main.js", 27) + "\n\n" + disk},
        {"name": "file_system", "args": {"operation": "write", "path": "tests/check_page.py", "content": script},
         "content": w("tests/check_page.py", len(script))},
        {"name": "execute", "args": {"command": "cd /workspace/projects/a1b2c3d4e5f6 && python3 tests/check_page.py scaffold"},
         "content": ("--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\n[scaffold] PASS\n" if run_ok else
                     "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\nTimeoutError\n")},
    ]


def test_4xo_a_from_disk_page_note_is_no_verdict():
    """§4XO run 1: the from-disk refusal says UNTESTED, not broken — its ✗ booked the page FAILED."""
    from ghost_agent.core import page_check as pc
    from ghost_agent.core.code_claims import unbacked_code_writes
    note = _4xo_r1_tools("pass")[1]["content"]
    assert pc.checks_in(note) == []
    throw = pc._THROW_LINE.format(pages="p/index.html", names="index.html")
    assert pc.checks_in(throw) == [(False, {"index.html"})]          # a page that throws still fails
    never, failed = unbacked_code_writes(_4xo_r1_tools("pass")[:2])
    assert failed == [] and "js/main.js" in never


def test_4xo_a_script_that_navigates_through_a_name_ran_its_page():
    """§4XO run 1 (task 1): `url = f"http://127.0.0.1:{port}/index.html"` + `page.goto(url, …)` passed; the gate
    still said index.html / main.js never ran and forced a repair round after "[scaffold] PASS"."""
    from ghost_agent.core.code_claims import unbacked_code_writes
    nav = 'def main(port):\n    url = f"http://127.0.0.1:{port}/index.html"\n    page.goto(url, wait_until="load")'
    assert unbacked_code_writes(_4xo_r1_tools(nav)) == ([], [])
    # a failing run is the script's failure, not the page's
    never, failed = unbacked_code_writes(_4xo_r1_tools(nav, run_ok=False))
    assert failed == ["tests/check_page.py"] and "index.html" in never
    # a name built from parts, or one name given two pages, names no ONE page
    for other in ('    url = "http://127.0.0.1:8000/index.html"\n    url += "/../b.html"\n    page.goto(url)',
                  '    url = "http://127.0.0.1:8000/index.html"\n    for url in pages:\n        page.goto(url)',
                  '    url = "http://127.0.0.1:8000/index.html"\n    url, n = pick(), 1\n    page.goto(url)',
                  '    url = base + "/index.html"\n    page.goto(url)',
                  # one name given a page AND something computed; a page next to an unknown second target
                  '    url = "http://127.0.0.1:8000/index.html"\n    if x:\n        url = base + "/b.html"\n    page.goto(url)',
                  '    page.goto("http://127.0.0.1:8000/index.html")\n    nxt = pick(base)\n    page.goto(nxt)',
                  '    url = "http://127.0.0.1:8000/index.html"\n    url = "http://127.0.0.1:8000/other.html"\n'
                  '    page.goto(url)'):
        never, _f = unbacked_code_writes(_4xo_r1_tools("def main(base):\n" + other))
        assert "index.html" in never and "js/main.js" in never


def _4xo_look_watch(tmp_path, files):
    from ghost_agent.core.project_turns import _TurnWatch
    root = tmp_path / "projects" / "a1b2c3d4e5f6"
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    w = _TurnWatch("a1b2c3d4e5f6", "t1", unattended=True, root=root)
    w.files = {rel: None for rel in files}
    return w


def test_4xo_a_task_that_wrote_a_drawing_page_is_told_to_look(tmp_path):
    """§4XO run 1 (operator: advisory at task close): torn triangles shipped after 11 data checks passed."""
    from ghost_agent.core.project_turns import look_note
    w = _4xo_look_watch(tmp_path, {"js/terrain.js": "const r = new THREE.WebGLRenderer({antialias: true});",
                                   "README.md": "WebGLRenderer"})
    note = look_note(w)
    assert "[LOOK] 'js/terrain.js' draws on a canvas" in note and "vision_analysis" in note
    # run 4 (scaffold task): "a `run` service" led to `run action=start` with no `where` — RUN ERROR, one call lost
    assert 'where=workspace`' in note and "`run action=start name=" in note and "`vision_analysis action=verify_ui`" in note
    # run 4 (terrain): the look asked "terrain or blank?" and vision passed sky showing through missing faces
    assert "ask whether anything is drawn WRONG (holes where the background shows through a surface" in " ".join(
        note.split())
    assert "Advice, not a gate" in note
    for txt in ("const ctx = c.getContext('2d');", 'gl = canvas.getContext("webgl2")',
                # run 2: the terrain module BUILDS the mesh and never makes the renderer — the torn faces are born here
                "const geometry = new THREE.BufferGeometry();",
                "g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));",
                "const g = new THREE.InstancedBufferGeometry();"):
        assert look_note(_4xo_look_watch(tmp_path, {"js/t.js": txt})), txt
    for name in ("js/t.ts", "js/t.cjs", "src/Scene.tsx"):
        assert look_note(_4xo_look_watch(tmp_path, {name: "new THREE.BufferGeometry()"})), name
    for txt in ("// a BufferGeometryUtils helper", "el.setAttribute('positional', 1)", "g.setAttribute('uv', a)"):
        assert look_note(_4xo_look_watch(tmp_path, {"js/t.js": txt})) == "", txt
    w.looked = True
    assert look_note(w) == ""                                       # it looked: nothing to say
    assert look_note(_4xo_look_watch(tmp_path, {"js/noise.js": "export function noise2D(x, y) { return 0; }",
                                                "docs/x.md": "WebGLRenderer"})) == ""


def test_4xo_the_look_advice_rides_on_a_done_close_until_the_turn_looks(tmp_path):
    import asyncio
    from ghost_agent.core.project_turns import _wrap_tools
    w = _4xo_look_watch(tmp_path, {"js/main.js": "renderer = new THREE.WebGLRenderer();"})
    import json
    done = '{"updated": [{"id": "t1", "status": "DONE"}], "closed": ["t1"]}'

    async def manage_projects(**kw):
        return done

    async def vision_analysis(**kw):
        return "The screenshot shows terrain with torn triangles."
    tools = _wrap_tools({"manage_projects": manage_projects, "vision_analysis": vision_analysis}, w)
    w.done_gate = lambda act, kw: None
    w.scope_refusal = lambda act, kw: None
    close = dict(action="task_update", task_id="t1", status="DONE")
    out = asyncio.run(tools["manage_projects"](**close))
    # review MAJOR: the advice rides INSIDE the close's JSON — text after it broke the close detection
    from ghost_agent.core.agent import _manage_projects_closed_a_task
    assert json.loads(out)["look"].startswith("[LOOK] 'js/main.js'")
    assert _manage_projects_closed_a_task("manage_projects", out)
    async def progress(**kw):
        return '{"updated": [{"id": "t1", "status": "IN_PROGRESS"}]}'
    assert "[LOOK]" not in asyncio.run(_wrap_tools({"manage_projects": progress}, w)["manage_projects"](
        action="task_update", task_id="t1", status="IN_PROGRESS"))
    w2 = _4xo_look_watch(tmp_path, {"js/main.js": "renderer = new THREE.WebGLRenderer();"})

    async def vision_down(**kw):
        return "SYSTEM ERROR: the vision model did not answer."
    t2 = _wrap_tools({"manage_projects": manage_projects, "vision_analysis": vision_down}, w2)
    w2.done_gate = lambda act, kw: None
    w2.scope_refusal = lambda act, kw: None
    asyncio.run(t2["vision_analysis"](action="describe_picture", target="/shot.png"))
    assert "look" in json.loads(asyncio.run(t2["manage_projects"](**close)))     # an error saw nothing
    # a re-close / refused close names nothing in `closed`: no advice
    async def reclose(**kw):
        return '{"updated": [{"id": "t1", "status": "DONE"}], "closed": []}'
    t3 = _wrap_tools({"manage_projects": reclose}, w2)
    assert "look" not in json.loads(asyncio.run(t3["manage_projects"](**close)))
    # a declared outcome keeps its status through the advice
    from ghost_agent.tools.outcome import ToolOutcome
    async def declared(**kw):
        return ToolOutcome.ok(done)
    t4 = _wrap_tools({"manage_projects": declared}, w2)
    out4 = asyncio.run(t4["manage_projects"](**close))
    assert isinstance(out4, ToolOutcome) and out4.declared and "look" in json.loads(str(out4))
    asyncio.run(tools["vision_analysis"](action="describe_picture", target="/shot.png"))
    assert asyncio.run(tools["manage_projects"](**close)) == done      # looked: the close is plain again


def test_4xo_only_a_vision_call_that_saw_the_picture_counts_as_a_look():
    """§4XO run 1 review: "SYSTEM ERROR …", "STATUS: BLOCKED …" and a declared failure set `looked`."""
    from ghost_agent.core.project_turns import _looked_ok
    from ghost_agent.tools.outcome import ToolOutcome
    assert _looked_ok("The screenshot shows green hills, trees and a blue sky; the faces are intact.")
    assert not _looked_ok("STATUS: BLOCKED — the site refused the image")        # not a failure by text
    assert not _looked_ok(ToolOutcome.failed("The vision node timed out after 300 s."))   # declared, plain text
    assert not _looked_ok("SYSTEM ERROR: the vision model did not answer.")
    assert not _looked_ok("")


def test_4xo_a_page_url_passed_through_a_helper_still_names_the_page():
    """§4XO run 1 review regression: the live check_page.py does `url = f"…/index.html"`, `run(page, url, …)`,
    `def run(page, url, check_fn, check_name): page.goto(url, …)` — a parameter rule made it unknown."""
    from ghost_agent.core.code_claims import unbacked_code_writes
    live = ('def run(page, url, check_fn, check_name):\n    page.goto(url, wait_until="domcontentloaded")\n'
            'def main(port, feature):\n    url = f"http://127.0.0.1:{port}/index.html"\n'
            '    ok = run(page, url, FEATURES[feature], feature)\n')
    assert unbacked_code_writes(_4xo_r1_tools(live)) == ([], [])
    other = live + '    run(page, "http://127.0.0.1:8000/other.html", None, "x")\n'
    assert "index.html" in unbacked_code_writes(_4xo_r1_tools(other))[0]
    default = 'def run(page, url="http://127.0.0.1:8000/other.html"):\n    page.goto(url)\n' \
              'url = "http://127.0.0.1:8000/index.html"\nrun(page)\n'
    assert "index.html" in unbacked_code_writes(_4xo_r1_tools(default))[0]
    # a helper no line calls is filled by something this text does not show (an import, a callback)
    uncalled = 'url = "http://127.0.0.1:8000/index.html"\ndef run(page, url):\n    page.goto(url)\nhooks = [run]\n'
    assert "index.html" in unbacked_code_writes(_4xo_r1_tools(uncalled))[0]


def test_4xo_execute_runs_a_node_module_script(tmp_path):
    """§4XO run 2: `tests_noise_tmp.mjs` — how Node runs an ES-module script — was refused as "not a script"."""
    from ghost_agent.tools.execute import _SCRIPT_RUNNERS, tool_execute
    assert _SCRIPT_RUNNERS["mjs"] == _SCRIPT_RUNNERS["cjs"] == _SCRIPT_RUNNERS["js"] == "node"
    for name in ("t.mjs", "t.cjs"):
        try:
            out = str(run(tool_execute(filename=name, content="console.log(1)", sandbox_dir=tmp_path,
                                       sandbox_manager=object())))
        except Exception as e:  # noqa: BLE001 — the stand-in sandbox cannot run it; the gate let it through
            out = repr(e)
        assert "ONLY for running scripts" not in out, name
    refused = str(run(tool_execute(filename="t.txt", content="x", sandbox_dir=tmp_path, sandbox_manager=object())))
    assert "ONLY for running scripts (.py, .sh, .js, .mjs, .cjs)" in refused


def test_4xo_a_refused_execute_wrote_no_file():
    """§4XO run 2: the refused `execute(filename='tests_noise_tmp.mjs', content=…)` was booked written + FAILED; the
    passing `node tests/test_noise.js` could not clear a file that never existed, and a repair round followed."""
    from ghost_agent.core.code_claims import unbacked_code_writes
    w = {"name": "file_system", "args": {"operation": "write", "path": "js/noise.js", "content": "export const n = 1;"},
         "content": "SUCCESS: Wrote 19 chars to 'js/noise.js'. Script-side path (from sandbox cwd): 'js/noise.js'."}
    refused = {"name": "execute", "args": {"filename": "tests_noise_tmp.mjs",
                                           "content": "import { n } from './js/noise.js';"},
               "content": ("--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\nSYSTEM ERROR: The 'execute' tool is "
                           "ONLY for running scripts (.py, .sh, .js).\nSYSTEM TIP: To RUN the code …")}
    ran = {"name": "execute", "args": {"command": "node --input-type=module -e \"import { n } from './js/noise.js';\""},
           "content": "--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\nok\n"}
    assert unbacked_code_writes([w, refused, ran]) == ([], [])
    # review: every other refusal before the write, from the real tool
    import asyncio
    from ghost_agent.tools.execute import tool_execute
    import tempfile
    from pathlib import Path
    sb = Path(tempfile.mkdtemp())
    for fn, c in (("a.py", "def (:"), ("../x.py", "print(1)"), ("t.ts", "x")):
        out = asyncio.run(tool_execute(filename=fn, content=c, sandbox_dir=sb, sandbox_manager=object()))
        assert unbacked_code_writes([{"name": "execute", "args": {"filename": fn, "content": c},
                                      "content": str(out)}]) == ([], []), (fn, str(out)[:120])
    # a script execute DID write and run, and that failed, is still booked
    wrote = {"name": "execute", "args": {"filename": "t.py", "content": "raise SystemExit(1)"},
             "content": "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\nTraceback …\n"}
    assert unbacked_code_writes([wrote])[1] == ["t.py"]


def test_4xo_a_closed_task_turn_may_still_fix_what_it_delivered(tmp_path):
    """§4XO run 2 (assembly task): "report what you did and stop" fought the [LOOK] advice ("fix it and close the
    task again"); the model re-argued it at every step of a real fog fix."""
    from ghost_agent.core.planning import ProjectPlan
    from ghost_agent.core.prompts import build_project_briefing
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")
    pid = store.create_project("Voxel", goal="a game")
    plan = ProjectPlan(store, pid)
    plan.add_task("one")
    plan.add_task("two")
    text = " ".join(build_project_briefing(store, pid, suppress_next_task=True, task_turn=True).split())
    assert "Do not start the next task" in text
    assert "Fixing what this task delivered (a check or a look that found it wrong) is still this turn's work" in text
    assert "report what you did and stop" not in text
    owner = " ".join(build_project_briefing(store, pid, suppress_next_task=True).split())
    assert "If the user asked for more than that one task, go on with the next one" in owner


def _4xo_deploy_rows(nav_text=None):
    from ghost_agent.tools.browser_tailnet import tailnet_refusal
    from ghost_agent.tools.outcome import ToolOutcome
    refusal = ToolOutcome.rejected("--- BROWSER RESULT ---\nSTATUS: ERROR\n"
                                   + (nav_text or tailnet_refusal("https://labs.tailnet-example.ts.net:20001/", None)),
                                   reason_code="browser_bad_arguments")
    return [{"name": "lab", "content": "lab_1df7f911: deployed . (42894 bytes) — app voxelcraft up — probe OK."},
            {"name": "lab", "content": "HTTP 200 OK\n<!DOCTYPE html>…"},
            {"name": "browser", "content": refusal}]


def test_4xo_a_deploy_that_ended_on_an_unreachable_page_is_no_failure():
    """§4XO run 2 (req 0acfca13): deploy, keep and `lab http` 200 all succeeded; a last browser call at the tailnet
    URL was refused ("the sandbox browser cannot reach the tailnet … use `lab http`") and the reply said so — the
    turn was booked FAILED ("structural failure: browser … refused navigation")."""
    from ghost_agent.core.agent import _terminal_failure
    from ghost_agent.distill.outcome_heuristics import unreachable_answered
    rows = _4xo_deploy_rows()
    said = "Deployed. My sandbox browser sits behind Tor, so I can't reach the tailnet URL myself."
    assert unreachable_answered(rows, said)
    assert _terminal_failure(1, True, rows, said, "deploy it") is False
    # the reply never said it — still a failure
    assert not unreachable_answered(rows, "Deployed and verified in the browser.")
    assert _terminal_failure(1, True, rows, "Deployed and verified in the browser.", "deploy it") is True
    # only the refusal ran: nothing else succeeded — the old rule stands
    assert not unreachable_answered(rows[-1:], said)
    # another failure after the last success — not this rule's shape
    boom = {"name": "execute", "content": "[FAILURE BANNER]\n--- EXECUTION RESULT ---\nEXIT CODE: 1\nboom"}
    assert not unreachable_answered(rows[:2] + [boom, rows[2]], said)
    # some other browser refusal is not the tailnet one
    assert not unreachable_answered(_4xo_deploy_rows("Missing 'operation'. Valid: navigate."), said)


def test_4xo_a_reply_naming_a_rendering_defect_is_no_screen_success():
    """§4XO run 2 review (MAJOR): verify_ui now says shows_problem for a scene drawn wrong; a reply that honestly
    names the defect in the same sentence got "Contradicted by the screen" and a failed turn."""
    from ghost_agent.core.code_claims import claims_screen_success
    for reply in ("The UI renders, though some triangles look stretched.",
                  "The page loads, with a few torn faces.",
                  "The page loads and the scene renders with a few torn faces.",
                  "The canvas renders with garbled geometry near the horizon.",
                  "The game appears, but with flickering bands.",
                  "The terrain renders with holes where the sky shows through."):
        assert claims_screen_success(reply) == "", reply
    assert claims_screen_success("The page loads and the terrain renders cleanly.") != ""
    # run 4 review (MAJOR): holes words only in an asserting form — these are success claims, kept
    for reply in ("The UI renders with no gaps.", "It renders now, no holes in the ground.",
                  "The game renders and the gaps between blocks are closed.",
                  "The canvas now renders the cave holes correctly.", "The UI renders with no see-through faces."):
        assert claims_screen_success(reply) != "", reply
    for reply in ("The terrain renders, but it has holes.", "The ground renders with visible gaps.",
                  "The world loads; the blue shows through the hills.", "The chunk renders see-through."):
        assert claims_screen_success(reply) == "", reply


def test_4xo_a_failed_streamed_row_keeps_a_failed_line_after_the_unreachable_lift():
    """§4XO run 2 review: the streamed "keep it failed" block put back the absence lift but not the unreachable one
    — a turn whose row is FAILED (untested write) and that ended on an answered tailnet refusal printed "ok"."""
    from ghost_agent.core.agent import _failed_row_terminal
    rows = _4xo_deploy_rows()
    said = "Deployed. I can't reach the tailnet URL from my sandbox browser."
    assert _failed_row_terminal(1, True, rows, said, "deploy it") is True
    assert _failed_row_terminal(0, False, rows, said, "deploy it") is False      # no strike, no failed last call
    absent = [{"name": "file_system", "content": "Error: 'js/x.js' does not exist in the sandbox."}]
    assert _failed_row_terminal(1, True, absent, "js/x.js does not exist.", "read js/x.js") is True
    assert _failed_row_terminal(1, True, rows, "Deployed and checked.", "deploy it") is False


def test_4xo_a_node_module_script_cannot_overwrite_the_module_it_loads(tmp_path):
    """§4XO run 2 review: .mjs / .cjs now run; `execute(filename='noise.mjs', content=<a test importing it>)` would
    have replaced the module with its own test (the guard knew only `require` in .js)."""
    from ghost_agent.tools.execute import _self_loading_overwrite
    for base, test in (("noise.mjs", "import { noise } from './noise.mjs';\nconsole.log(noise(1));"),
                       ("noise.cjs", "const n = require('./noise.cjs');"),
                       ("noise.js", "const { noise } = await import('./noise.js');"),
                       ("noise.js", "import { noise } from './noise.js';"),
                       ("noise.js", "const n = require('./noise');")):
        (tmp_path / base).write_text("export function noise(x) { return x; }\n")
        assert _self_loading_overwrite(base, test, tmp_path / base, tmp_path), (base, test)
    # a rewrite of the module itself, or a test file naming itself, is not blocked
    assert not _self_loading_overwrite("noise.mjs", "export function noise(x) { return 2 * x; }",
                                       tmp_path / "noise.mjs", tmp_path)
    (tmp_path / "noise.test.mjs").write_text("old")
    assert not _self_loading_overwrite("noise.test.mjs", "import './noise.test.mjs';",
                                       tmp_path / "noise.test.mjs", tmp_path)


def test_4xo_a_python_test_that_spawns_node_runs_the_module_it_names():
    """§4XO run 3 (noise task): `tests/check_noise.py` built `ROOT / "js" / "noise.js"`, copied it to a temp .mjs and
    ran `subprocess.run(["node", "--input-type=module", "-e", worker])` — exit 0, all checks passed — and
    js/noise.js was still booked never run (repair round)."""
    from ghost_agent.core.code_claims import unbacked_code_writes
    noise = {"name": "file_system", "args": {"operation": "write", "path": "js/noise.js",
                                             "content": "export function noise2(x, y) { return 0; }"},
             "content": "SUCCESS: Wrote 43 chars to 'js/noise.js'. Script-side path (from sandbox cwd): 'js/noise.js'."}

    def test_row(body):
        return {"name": "file_system", "args": {"operation": "write", "path": "tests/check_noise.py", "content": body},
                "content": "SUCCESS: Wrote 300 chars to 'tests/check_noise.py'. Script-side path (from sandbox cwd): "
                           "'tests/check_noise.py'."}
    ran = {"name": "execute", "args": {"command": "python3 tests/check_noise.py"},
           "content": "--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\nPASS determinism\n"}
    spawns = ('import pathlib, shutil, subprocess\nROOT = pathlib.Path(__file__).resolve().parent.parent\n'
              'NOISE_JS = ROOT / "js" / "noise.js"\nshutil.copy(NOISE_JS, "/tmp/n.mjs")\n'
              'subprocess.run(["node", "--input-type=module", "-e", "import \'/tmp/n.mjs\'"], check=True)\n')
    assert unbacked_code_writes([noise, test_row(spawns), ran]) == ([], [])
    one_literal = spawns.replace('ROOT / "js" / "noise.js"', 'ROOT / "js/noise.js"')
    assert unbacked_code_writes([noise, test_row(one_literal), ran]) == ([], [])
    # r4 stays: naming the file without spawning node is data (a tar / deploy list, a text check)
    reads = 'import pathlib\nsrc = (pathlib.Path("js") / "noise.js").read_text()\nassert "export" in src\n'
    assert unbacked_code_writes([noise, test_row(reads), ran])[0] == ["js/noise.js"]
    listed = 'FILES = ["node", "js/noise.js"]\nprint(FILES)\n'           # a list, not a process call
    assert unbacked_code_writes([noise, test_row(listed), ran])[0] == ["js/noise.js"]
    commented = '# subprocess.run(["node", x])\nNOISE = "js/noise.js"\n'
    assert unbacked_code_writes([noise, test_row(commented), ran])[0] == ["js/noise.js"]


def test_4xo_a_python_test_that_drives_a_browser_runs_the_modules_it_imports():
    """§4XO run 3 (trees task): `tests/check_trees.py` served the project and ran `page.evaluate("… await
    import('/js/trees.js') …")` through Playwright — exit 0 — and js/trees.js stayed never run (repair round)."""
    from ghost_agent.core.code_claims import unbacked_code_writes
    trees = {"name": "file_system", "args": {"operation": "write", "path": "js/trees.js",
                                             "content": "export function scatterTrees(w) { return []; }"},
             "content": "SUCCESS: Wrote 46 chars to 'js/trees.js'. Script-side path (from sandbox cwd): 'js/trees.js'."}

    def test_row(body):
        return {"name": "file_system", "args": {"operation": "write", "path": "tests/check_trees.py", "content": body},
                "content": "SUCCESS: Wrote 400 chars to 'tests/check_trees.py'. Script-side path (from sandbox cwd): "
                           "'tests/check_trees.py'."}
    ran = {"name": "execute", "args": {"command": "python3 tests/check_trees.py"},
           "content": "--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\nALL PASS\n"}
    worker = 'WORKER = """async () => { const t = await import(\'/js/trees.js\'); return t.scatterTrees({}); }"""\n'
    drives = (worker + "from playwright.sync_api import sync_playwright\nwith sync_playwright() as p:\n"
              "    page = p.chromium.launch().new_page()\n    page.goto('http://localhost:8100/index.html')\n"
              "    page.evaluate('(' + WORKER + ')()')\n")
    assert unbacked_code_writes([trees, test_row(drives), ran]) == ([], [])
    # naming playwright only in a comment or a string drives nothing
    assert unbacked_code_writes([trees, test_row(worker + "# with sync_playwright() as p: page.goto(u)\n"), ran])[0] \
        == ["js/trees.js"]
    assert unbacked_code_writes([trees, test_row(worker + "NOTE = 'page.goto(url)'\n"), ran])[0] == ["js/trees.js"]


def test_4xo_the_js_run_credit_review_cases():
    """§4XO run 3 review: the run folder is not the script's root; pytest reaches the rule; a syntax check, a
    bundler or an object's own `.goto(` runs no module; comments name nothing; imports of a credited module count."""
    from ghost_agent.core.code_claims import unbacked_code_writes

    def w(path, body):
        return {"name": "file_system", "args": {"operation": "write", "path": path, "content": body},
                "content": f"SUCCESS: Wrote {len(body)} chars to '{path}'. Script-side path (from sandbox cwd): "
                           f"'{path}'."}

    def ran(cmd):
        return {"name": "execute", "args": {"command": cmd},
                "content": "--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\nok\n"}
    noise = w("js/noise.js", "export const n = 1;")
    spawn = ('import pathlib, subprocess\nROOT = pathlib.Path(__file__).resolve().parent.parent\n'
             'MOD = ROOT / "js" / "noise.js"\nsubprocess.run(["node", "--input-type=module", "-e", f"import {MOD}"])\n')
    for cmd in ("cd tests && python3 check.py", "pytest tests/check.py", "python3 -m pytest tests/check.py",
                "python3 -m pytest tests/check.py::test_noise -q"):
        t = w("tests/check.py", spawn)
        assert unbacked_code_writes([noise, t, ran(cmd)]) == ([], []), cmd
    for body in ('import subprocess\nM = "js/noise.js"\nsubprocess.run(["node", "--check", M])\n',
                 'import subprocess\nSRC = ["js/noise.js"]\nsubprocess.run(["node", "node_modules/.bin/esbuild", *SRC])\n',
                 'class R:\n    def goto(self, u): pass\nR().goto("/home")\nPAGES = ["js/noise.js"]\n',
                 'import subprocess\n# the module is "js/noise.js"\nsubprocess.run(["node", "x.mjs"])\n'):
        assert unbacked_code_writes([noise, w("tests/check.py", body), ran("python3 tests/check.py")])[0] \
            == ["js/noise.js"], body
    # the modules a credited module imports ran with it
    trees = w("js/trees.js", "import { n } from './noise.js';\nexport const t = n;")
    drive = ('from playwright.sync_api import sync_playwright\nwith sync_playwright() as p:\n'
             '    page = p.chromium.launch().new_page()\n    page.goto("http://localhost:8100/")\n'
             '    page.evaluate("async () => (await import(\'/js/trees.js\')).t")\n')
    assert unbacked_code_writes([noise, trees, w("tests/check.py", drive), ran("python3 tests/check.py")]) == ([], [])


def test_4xo_a_sandbox_only_server_port_is_marked_in_the_briefing(tmp_path, monkeypatch):
    """§4XO run 4 + 5: the owner report offered "the dev server on port 8600 — take it for a spin"; 8600 is not
    published by the sandbox (the `run start` result said so, many turns earlier). The RUNNING line now says it."""
    from types import SimpleNamespace
    from ghost_agent.core.prompts import build_project_briefing
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.memory.run_registry import registry_for
    from ghost_agent.tools import runs as R
    store = ProjectStore(tmp_path / "ps", sandbox_root=tmp_path / "sb")
    pid = store.create_project("Voxel")
    (tmp_path / "memory").mkdir()
    ctx = SimpleNamespace(args=SimpleNamespace(labs_host="", labs_key_file=""), memory_dir=tmp_path / "memory",
                          sandbox_dir=tmp_path, sandbox_manager=None, tor_proxy=None, current_project_id=pid,
                          conversation_key="c1")
    reg = registry_for(ctx)
    for name, port in (("dev", 8600), ("pub", 8101)):
        reg.add(name=name, place="workspace", lifetime="server", command="x", port=port, owner=f"project:{pid}",
                origin="owner", backend="services", backend_ref=name)
    svc = SimpleNamespace(list_entries=lambda: [], _binds_host_netns=lambda: False,
                          _published_ports=lambda: {8100, 8101, 8102})
    monkeypatch.setattr(R, "_supervisors", lambda *a, **k: (svc, None))
    running = R.project_running_summary(ctx, pid)
    assert {r["name"]: r["sandbox_only"] for r in running} == {"dev": True, "pub": False}
    text = " ".join(build_project_briefing(store, pid, running=running).split())
    assert "run dev · server · workspace · port 8600 (inside the sandbox only — the owner's browser cannot open " \
           "it: never offer it as a link; to let the owner open it, `run stop` it and `run start` it on a " \
           "published port)" in text
    assert "port 8101 (inside" not in text
    calls = []
    svc._binds_host_netns = lambda: calls.append(1) or True     # host network: every port is on the host already
    reg.add(name="dev2", place="workspace", lifetime="server", command="x", port=8601, owner=f"project:{pid}",
            origin="owner", backend="services", backend_ref="dev2")
    assert not any(r["sandbox_only"] for r in R.project_running_summary(ctx, pid))
    assert len(calls) == 1                                      # review r1: one docker read a summary, not one a row
    svc._binds_host_netns = lambda: False
    svc._published_ports = lambda: None                         # unknown → the configured range (8100-8104)
    assert {r["name"]: r["sandbox_only"] for r in R.project_running_summary(ctx, pid)} == {
        "dev": True, "pub": False, "dev2": True}
    monkeypatch.setattr(R, "_supervisors", lambda *a, **k: (None, None))
    assert not any(r["sandbox_only"] for r in R.project_running_summary(ctx, pid))


def test_4xo_a_listing_from_an_earlier_turn_is_no_after_image(tmp_path):
    """§4XO run 7: the create turn took no screenshot; the previous turn's `ls -la` named webOS screenshots, the
    newest won as "after", and vision refuted the plan reply ("only the webOS desktop")."""
    import os
    import time
    from ghost_agent.core.agent import _select_visual_evidence
    old = tmp_path / "webos_desktop.png"
    old.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    os.utime(old, (time.time() - 60,) * 2)
    history = [{"role": "user", "content": "delete the voxel game"},
               {"role": "assistant", "content": "", "tool_calls": [
                   {"id": "c1", "type": "function", "function": {"name": "execute",
                                                                 "arguments": "{\"command\": \"ls -la\"}"}}]},
               {"role": "tool", "tool_call_id": "c1", "content": "-rw-r--r-- 1 root root 812 webos_desktop.png"},
               {"role": "user", "content": "Create a new project: a 3D voxel game with a canvas and textures"}]
    # the old reading: an earlier turn's listing is "this turn's render"
    assert _select_visual_evidence(history, "Create a new project", tmp_path)[1] is not None
    # bounded to this turn's tools: a plan turn rendered nothing
    assert _select_visual_evidence(history, "Create a new project", tmp_path,
                                   turn_tools=[{"name": "manage_projects", "content": "{\"created\": true}",
                                                "args": {"action": "create"}}])[1] is None
    # review r1: an `ls` in THIS turn names the old file too — written before the request, it is no render
    ls_turn = [{"name": "manage_projects", "content": "ok", "args": {"action": "create"}},
               {"name": "execute", "content": "-rw-r--r-- 1 root root 812 webos_desktop.png", "args": {"command": "ls -la"}}]
    assert _select_visual_evidence(history, "Create a new project", tmp_path, turn_tools=ls_turn)[1] is not None
    assert _select_visual_evidence(history, "Create a new project", tmp_path, turn_tools=ls_turn,
                                   since=time.time() - 5)[1] is None
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n" + b"1" * 64)
    got = _select_visual_evidence(history, "look at it", tmp_path, since=time.time() - 5, turn_tools=[
        {"name": "browser", "content": "screenshot saved", "args": {"operation": "screenshot", "out_path": "shot.png"}}])
    assert got[1] and got[1].endswith("shot.png")


def test_4xo_the_run_supervisors_records_are_not_shell_writable():
    """§4XO run 7: "delete the voxel game … confirm nothing of it remains" → `rm -rf .services/*voxel*`, then
    `*mc-*` and another conversation's `minecraft-test` — the `run` tool's own state, scrubbed by shell. Review r1:
    the retry routes (cd then rm, xargs, -exec, cp, perl -i, python rmtree) are writes too."""
    from ghost_agent.tools.execute import _supervisor_files_block as B
    for cmd in ("rm -rf .services/*voxel*.cmd.sh .services/state/*voxel*",
                "cd /workspace && rm -f .services/83d924df79c2--mc-server.cmd.sh",
                "rm -rf /workspace/.services/state/x", "mv .services/a.log /tmp/",
                "echo x > .services/registry.json", "sed -i 's/a/b/' /workspace/.services/registry.json",
                "find /workspace/.services -name '*voxel*' -delete", "truncate -s0 .services/x.log",
                "cd /workspace/.services && rm -f *voxel*", "find /workspace/.services -name '*v*' | xargs rm -f",
                "find .services -exec /bin/rm {} \\;", "sed --in-place 's/a/b/' .services/r",
                "perl -pi -e 's/a/b/' .services/r", "cp /dev/null .services/r", "echo x >| ./.services/r",
                "python3 -c \"import shutil; shutil.rmtree('/workspace/.services')\""):
        assert "SYSTEM BLOCK" in B(cmd), cmd
    for cmd in ("ls -la .services/", "cat .services/x.log | head", "grep -il voxel .services/registry.json",
                "head -5 .services/*--voxel*.cmd.sh", "rm -rf build dist", "rm -f projects/abc/.servicesx",
                "rm -rf projects/p1/.services/x", "rm a.txt # look at .services later",
                "python3 -m http.server --directory /workspace/projects/x", "ls services/ && rm -f my.services", ""):
        assert B(cmd) == "", cmd
    # inside a project, a relative `.services` is the project's own folder; the absolute path is still refused
    assert B("rm -rf .services/x", workdir="/workspace/projects/1c76b3f33899") == ""
    assert "SYSTEM BLOCK" in B("rm -rf /workspace/.services/x", workdir="/workspace/projects/1c76b3f33899")


def test_4xo_run_refuses_what_execute_refuses_on_the_supervisor_records():
    """§4XO run 7 r1: `run` repeats execute's shell guards — it skipped this one."""
    from types import SimpleNamespace
    from ghost_agent.tools.runs import _shell_guard_refusal
    out = _shell_guard_refusal(SimpleNamespace(project_store=None), "conversation:x", "rm -rf /workspace/.services/*voxel*")
    assert out is not None and "run_supervisor_files_blocked" in repr(getattr(out, "reason_code", "")) + str(out.__dict__ if hasattr(out, "__dict__") else "") or "SYSTEM BLOCK" in str(out)
    assert _shell_guard_refusal(SimpleNamespace(project_store=None), "conversation:x", "ls /workspace/.services") is None


def test_4xo_another_sessions_state_of_work_is_not_in_the_scrapbook():
    """§4XO run 7: run 6's cancelled build note (session A) sat in session B's SCRAPBOOK as "the previous turn of this
    conversation … these files exist now"; its own session still gets it, through its own section."""
    from ghost_agent.memory.scratchpad import Scratchpad
    from ghost_agent.core.task_state import persist_state_of_work, recall_state_of_work
    sp = Scratchpad()
    assert persist_state_of_work(sp, "session-A", "The previous turn of this conversation did not finish.")
    sp.set("owner_note", "keep me", namespace=None)
    listed = sp.list_all(hide_internal=True)
    assert "_state_of_work" not in listed and "did not finish" not in listed and "owner_note" in listed
    assert "did not finish" in recall_state_of_work(sp, "session-A")
    assert recall_state_of_work(sp, "session-B") == ""


@pytest.mark.asyncio
async def test_4xo_state_of_work_is_the_systems_key_for_the_scratchpad_tool():
    """§4XO run 7 r1: the tool's `list` hides it and `clear` spares it (it wiped every session's note)."""
    from ghost_agent.memory.scratchpad import Scratchpad
    from ghost_agent.core.task_state import persist_state_of_work, recall_state_of_work
    from ghost_agent.tools.memory import tool_scratchpad
    sp = Scratchpad()
    persist_state_of_work(sp, "session-A", "The previous turn of this conversation did not finish.")
    sp.set("owner_note", "keep me", namespace=None)
    assert "did not finish" not in str(await tool_scratchpad(action="list", scratchpad=sp))
    await tool_scratchpad(action="clear", scratchpad=sp)
    assert "did not finish" in recall_state_of_work(sp, "session-A")


def test_4xo_an_expired_state_of_work_note_is_deleted_when_read():
    from ghost_agent.memory.scratchpad import Scratchpad
    from ghost_agent.core import task_state as TS
    sp = Scratchpad()
    sp.set(TS._sow_key("s1"), {"text": "old", "at": 1.0}, namespace=None)
    assert TS.recall_state_of_work(sp, "s1") == ""
    assert sp.get(TS._sow_key("s1")) is None


def test_4xo_a_deploy_checked_through_the_lab_is_not_empty_evidence():
    """§4XO run 7 "deploy it": browser refused the tailnet URL, `lab http` fetched the page (200); the late verifier
    booked the turn REFUTED "every retrieval came back empty (browser: status: error)"."""
    from ghost_agent.core.turn_state_check import _check_empty_evidence
    body = ("It's deployed and live. I stopped the sandbox-only dev server, kept a static-site lab as production and "
            "deployed the project folder as is; the deploy probe passed. I fetched the served page through the lab "
            "itself: HTTP 200, returning the game's index.html with its importmap and js/main.js. Play it here.")
    refused = {"name": "browser", "arguments": {"operation": "navigate", "url": "https://disorder.example.ts.net:20001/"},
               "content": "[FAILURE BANNER]\n--- BROWSER RESULT ---\nSTATUS: ERROR\nRefused navigation: disorder.example."
                          "ts.net is a tailnet address. The browser runs inside the sandbox behind Tor"}
    lab_ok = {"name": "lab", "arguments": {"action": "http", "path": "/"},
              "content": "[lab_0908bfb0/site:8080/] HTTP 200\n<!DOCTYPE html>\n<html lang=\"en\">"}
    lab_bad = dict(lab_ok, content="[lab_0908bfb0/site:8080/] HTTP 502\nBad Gateway")
    assert _check_empty_evidence(body, [refused, lab_ok]) is None
    assert _check_empty_evidence(body, [refused])     # a refused page alone stays unread (claiming it is the defect)
    failed = {"name": "browser", "arguments": {"operation": "navigate", "url": "https://example.org/"},
              "content": "--- BROWSER RESULT ---\nSTATUS: ERROR\nnet::ERR_NAME_NOT_RESOLVED"}
    assert _check_empty_evidence(body, [failed, lab_bad])           # a real failure still refutes
    assert _check_empty_evidence(body, [failed, lab_ok]) is None
    # r1: a path holding `]` is still a 200; a path echoing "] HTTP 200" before a real 500 is not
    assert _check_empty_evidence(body, [failed, dict(lab_ok, content="[lab_0908bfb0/site:8080/a?x[]=1] HTTP 200\nok")]) is None
    assert _check_empty_evidence(body, [failed, dict(lab_ok, content="[lab_0908bfb0/site:8080/] HTTP 200] HTTP 500\nerr")])
    # r1: the deploy's own host probe fetched the app
    probe = {"name": "lab", "arguments": {"action": "deploy"},
             "content": "lab_0908bfb0: deployed . (302789 bytes) — app voxelcraft up — https://x.example/; probe OK. Left out"}
    assert _check_empty_evidence(body, [refused, probe]) is None
    assert _check_empty_evidence(body, [refused, dict(probe, content="LAB ERROR (app_not_up): probe failed")])


def test_4xo_a_task_closed_over_a_screen_problem_carries_the_warning():
    """§4XO run 8: the trees task's turn was footered "Contradicted by the screen" (vision: gray ground), its row
    kept "written and verified", and the owner's batch summary said "all green"."""
    from ghost_agent.core.code_claims import screen_contradiction_note
    from ghost_agent.core.project_turns import screen_warning_of, SCREEN_WARNING_MARK
    import json as _json
    from ghost_agent.tools.outcome import ToolOutcome
    v = {"answer": "YES", "confidence": 0.85, "shows_problem": True,
         "evidence": "the terrain itself is a dark gray/stone color rather than the expected green grass"}
    tools = [{"role": "tool", "name": "vision_analysis",
              "content": ToolOutcome.ok("UI VERIFICATION RESULT (judged from pixels only):\n" + _json.dumps(v),
                                        world_changed=False),
              "call_args": {"action": "verify_ui", "target": "trees_look.png", "prompt": "trees ok?"}}]
    reply = "Task done and closed. The game now renders the trees on the terrain, visually confirmed."
    note = screen_contradiction_note(reply, tools)
    assert note, "fixture must produce the real footer"
    w = screen_warning_of(reply + note)
    assert w.startswith("[" + SCREEN_WARNING_MARK) and "trees_look.png" in w and "dark gray" in w
    assert "game now renders" not in w                          # the warning, never the turn's own claim
    assert screen_warning_of(reply) == ""
