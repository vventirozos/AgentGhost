"""§4OI — the §4OH open items: the download link in TASK STATE (in test_4og_dev_loop), untested build
claims (an inline-handler check; a file left unfinished in parts)."""
import asyncio

from ghost_agent.core.agent import unfinished_parts_note, delivered_ok_from_calls
from ghost_agent.core import task_state as TS
from ghost_agent.core.reply_smoothing import strip_system_notes
from ghost_agent.distill.schema import ToolCall
from ghost_agent.tools import file_system as FS
from ghost_agent.tools.file_system import html_handler_note, tool_file_system


# ── (iii) builds claimed working ─────────────────────────────────────────── #

WEBOS = """<html><body>
<button onclick="calcInput('7')">7</button><button onclick="calcEval()">=</button>
<button onclick="openApp('calc')">Calc</button><div onclick="alert('x')"></div><button onclick="Game.start()">go</button>
<script>
function openApp(n){ buildCalculator(n); }
function buildCalculator(id){ window['calcInput_'+id] = function(d){}; }
</script></body></html>"""


def test_the_handler_check_names_handlers_no_script_defines():
    """Fails where the census webOS shipped `onclick="calcInput('7')"` with
    only `window['calcInput_'+id]` defined — every button threw — and the
    reply said "verified"."""
    note = html_handler_note(WEBOS)
    assert "`calcEval`" in note and "`calcInput`" in note and "openApp" not in note and "alert" not in note
    assert "Game" not in note                                              # a dotted call is not checked
    ok = WEBOS.replace("function openApp", "function calcInput(d){}\nfunction calcEval(){}\nfunction openApp")
    assert html_handler_note(ok) == ""
    assert html_handler_note(WEBOS.replace("function openApp", "window.calcInput = function(){};\nconst calcEval = () => 1;\nfunction openApp")) == ""
    # a page that loads a local script file is not judged (we cannot see it)
    assert html_handler_note(WEBOS.replace("<script>", '<script src="app.js"></script><script>')) == ""
    # a CDN library does not stop the check; a first-party absolute URL does (r1 m3)
    assert html_handler_note(WEBOS.replace("<script>", '<script src="https://cdn.jsdelivr.net/npm/three/build/three.js"></script><script>')) != ""
    assert html_handler_note(WEBOS.replace("<script>", '<script src="https://example.com/app.js"></script><script>')) == ""
    assert html_handler_note("<html><body>no scripts</body></html>") == ""
    # a module script's functions are NOT global: still named (r1 m3)
    assert "`calcInput`" in html_handler_note(WEBOS.replace("<script>", '<script type="module">function calcInput(){}</script><script>'))
    # tutorial code shown on the page is not markup; dynamic globals are not judged (r1 m3)
    tut = '<pre>&lt;button onclick="doIt()"&gt;</pre><button onclick="openApp(1)">x</button><script>function openApp(){}</script>'
    assert html_handler_note(tut) == ""
    assert html_handler_note(WEBOS.replace("function openApp", "Object.assign(window, mod);\nfunction openApp")) == ""
    # the scan is linear: 60k unclosed <script does not hang (r1 m2)
    import time
    t0 = time.time(); html_handler_note('<button onclick="x()">' + "<script " * 60000); assert time.time() - t0 < 2


def _fs(sb, **kw):
    return asyncio.run(tool_file_system(sandbox_dir=sb, **kw))


def test_write_edit_and_the_closing_append_carry_the_handler_note_without_failing(tmp_path):
    r = _fs(tmp_path, operation="write", path="os.html", content=WEBOS)
    assert str(r).startswith("SUCCESS: Wrote") and "HANDLER CHECK" in str(r)
    assert getattr(r, "status", None) is None or str(getattr(r.status, "value", r.status)) == "ok"   # advisory, not a failure
    fs_ok = WEBOS.replace("function openApp", "function calcInput(d){}\nfunction calcEval(){}\nfunction openApp")
    _fs(tmp_path, operation="read", path="os.html")
    r = _fs(tmp_path, operation="edit", path="os.html", old_string="function openApp",
            new_string="function calcInput(d){}\nfunction calcEval(){}\nfunction openApp")
    assert str(r).startswith("SUCCESS") and "HANDLER CHECK" not in str(r)
    # an edit that leaves a handler undefined is named (battery H7)
    r = _fs(tmp_path, operation="edit", path="os.html", old_string="<button onclick=\"openApp('calc')\">",
            new_string="<button onclick=\"launchApp('calc')\">")
    assert str(r).startswith("SUCCESS") and "`launchApp`" in str(r)
    # parts: no note on a FIRST part even when it carries a whole broken page (battery H8;
    # §4SH: a first part through </html> is a skeleton the next parts append to)
    r0 = _fs(tmp_path, operation="write", path="q.html", content=WEBOS, more_parts=True)
    assert "HANDLER CHECK" not in str(r0) and "taken as the LAST part" not in str(r0)
    head, tail = WEBOS.split("<script>")
    r1 = _fs(tmp_path, operation="write", path="p.html", content=head, more_parts=True)
    assert "HANDLER CHECK" not in str(r1)
    r2 = _fs(tmp_path, operation="write", path="p.html", content="<script>" + tail, append=True)
    assert "HANDLER CHECK" in str(r2) and "`calcEval`" in str(r2)


def test_a_file_left_open_in_parts_is_named_in_task_state_and_judged_at_the_reply(tmp_path):
    """Fails where the census voxel game was written with more_parts=true, the
    last part never came, and the reply said "complete — open it and play" —
    and (§4SH, req cb27058e) where a COMPLETE page left open by the flag was
    reported "incomplete and never checked"."""
    from ghost_agent.utils.logging import request_id_context
    tok = request_id_context.set("req-4oi-parts")
    note_of = lambda: asyncio.run(unfinished_parts_note("req-4oi-parts"))   # noqa: E731
    try:
        _fs(tmp_path, operation="write", path="game/index.html", content="<html><body>", more_parts=True)
        assert FS.files_left_in_progress("req-4oi-parts")
        rows = [{"name": "file_system", "args": {"operation": "write", "path": "game/index.html"},
                 "content": "SUCCESS: Wrote 12 chars to 'game/index.html'. Script-side path (from sandbox cwd): 'game/index.html'."}]
        text = TS.render_task_state(rows, ask="build it", turn=3)
        assert "Open for parts" in text and "`index.html` (12 bytes, ends «…<html><body>»)" in text
        assert "append=true, content=''" in text                    # the close is always within reach
        note = note_of()
        assert "`index.html` was written in parts and was left open for more" in note
        assert "cut short" in note
        assert not FS.files_left_in_progress("req-4oi-parts")       # the reply closed it
        # the note is ours: it hands nothing over and is stripped for the judges
        wrote = ToolCall(name="file_system", arguments={"operation": "write", "path": "game/index.html"},
                         result="SUCCESS: Wrote 12 chars to 'game/index.html'.")
        assert not delivered_ok_from_calls([wrote], "The project is complete." + note)
        assert strip_system_notes("The project is complete." + note) == "The project is complete."
        assert "Open for parts" not in TS.render_task_state(rows, turn=4)
        # a file whose content passes its check says nothing (req cb27058e)
        _fs(tmp_path, operation="write", path="a.py", content="x = 1\n", more_parts=True)
        assert note_of() == ""
        # a broken one is named with what its check found
        _fs(tmp_path, operation="write", path="b.py", content="def f(:\n", more_parts=True)
        assert "`b.py`" in note_of()
        # a kind nothing checks shows its end, for the owner to judge
        _fs(tmp_path, operation="write", path="story.md", content="Chapter one ends here", more_parts=True)
        assert "«…Chapter one ends here»" in note_of()
        # a deleted parts file is not "unfinished"; a renamed one follows the file (r1 m5)
        _fs(tmp_path, operation="write", path="g.html", content="<html>", more_parts=True)
        _fs(tmp_path, operation="delete", path="g.html")
        assert note_of() == ""
        _fs(tmp_path, operation="write", path="h.html", content="<html>", more_parts=True)
        _fs(tmp_path, operation="rename", path="h.html", destination="i.html")
        assert "`i.html`" in note_of()
    finally:
        FS.forget_request_receipts("req-4oi-parts")
        request_id_context.reset(tok)


def test_both_reply_paths_append_the_unfinished_parts_note():
    from ghost_agent.core import agent as ag
    from tests.pin_ast import tree, calls, U
    sites = calls(tree(ag), "unfinished_parts_note")
    assert len(sites) == 2 and {U(c.args[0]) for c in sites} == {"request_id_context.get() or req_id", "_stream_req_id"}


# ── reader round 2 ───────────────────────────────────────────────────────── #

def test_download_links_never_double_the_project_prefix():
    runs = [{"name": "file_system", "arguments": {"operation": "edit", "path": "projects/p1/app/index.html"},
             "content": "SUCCESS: edited"}]
    links = TS._download_links(runs, ["projects/p1/app/index.html"], prefix="projects/p1/")
    assert links and "/api/download/projects/p1/app/index.html" in links[0] and "projects/p1/projects" not in links[0]
    plain = TS._download_links([], ["/workspace/out/a b.md"], prefix="projects/p1/")
    assert "/api/download/projects/p1/out/a%20b.md" in plain[0]


def test_handler_check_ignores_comments_and_honours_module_window_assignments():
    page = """<html><body><!-- <button onclick="oldThing()">x</button> -->
<button onclick="go()">go</button><button onclick="stop()">s</button>
<script type=module>window.go = () => 1; function stop(){}</script></body></html>"""
    note = html_handler_note(page)
    assert "oldThing" not in note
    assert "stop" in note                       # module-scope function is not global
    assert not __import__("re").search(r"\bgo\b", note.replace("stop", ""))


def test_a_deleted_part_file_is_not_reported_unfinished(tmp_path):
    p = tmp_path / "Page.html"
    p.write_text("x")
    FS._IN_PROGRESS[("req-4oi-gone", str(p))] = 1
    try:
        assert FS.files_left_in_progress("req-4oi-gone") == [str(p)]
        p.unlink()
        assert FS.files_left_in_progress("req-4oi-gone") == []
        assert ("req-4oi-gone", str(p)) not in FS._IN_PROGRESS
    finally:
        FS._IN_PROGRESS.pop(("req-4oi-gone", str(p)), None)


# ── reader round 3 ───────────────────────────────────────────────────────── #

def test_a_project_subfolder_named_projects_still_gets_the_prefix():
    runs = [{"name": "file_system", "arguments": {"operation": "write", "path": "projects/views.py"},
             "content": "SUCCESS: wrote"}]
    links = TS._download_links(runs, ["projects/views.py"], prefix="projects/p1/")
    assert "/api/download/projects/p1/projects/views.py" in links[0]


def test_comments_inside_scripts_are_script_text_and_the_strip_is_linear():
    import time
    assert html_handler_note('<button onclick="go()">x</button><script><!--\nfunction go(){}\n//--></script>') == ""
    assert html_handler_note('<button onclick="go()">x</button>'
                             '<script>const o="<!--"; function go(){} const c="-->";</script>') == ""
    assert "go" in html_handler_note('<button onclick="go()">x</button><!-- <script>function go(){}</script> -->'
                                     '<script>function other(){}</script>')
    t0 = time.monotonic()
    FS._markup_without_comments("<!--" * 40_000)
    FS._markup_without_comments("<pre" * 40_000)
    html_handler_note('<script>x</script><b onclick="f()">' + "<!--<pre " * 50_000)
    assert time.monotonic() - t0 < 2.0


def test_an_unclosed_comment_hides_the_rest_of_the_page():
    page = '<script>function ok(){}</script><b onclick="ok()">a</b><!-- old: <b onclick="gone()">b</b>'
    assert html_handler_note(page) == ""
