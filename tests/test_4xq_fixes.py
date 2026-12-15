"""§4XQ (12-15 review of the Minecraft requests): the nine fixes.

1 a temporary static-site lab deploys (into /app); a put outside /app is said to be unserved; create / keep say
  what a conversation's lab can do · 2 a pixel / measured claim needs a measurement that saw it · 3 the checklist
  records an item's own check run by hand, and a stale-only line shows once per request · 4 the browser says a
  url-less call and a screenshot load the page anew · 5 a reply whose only link is localhost gets a note · 6 the
  third problem-seeing look says to measure · 7 a file that ends early is offered the append road · 8 a hidden
  element is not "no such element"; vision verdicts reach the log; the narrator sees more of the arguments.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.tools import labs as L
from ghost_agent.tools.outcome import OutcomeStatus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_4sx_b_lab_tool import FakeLabs, LAB, _ctx, _detail  # noqa: E402
from ghost_agent.core import request_scope as RS  # noqa: E402


@pytest.fixture
def scope():
    toks = []

    def _set(ctx, origin="owner"):
        toks.append(RS.install(RS.RequestScope(conversation_key=ctx.conversation_key,
                                               project_id=ctx.current_project_id, origin=origin, context=ctx)))
    yield _set
    for t in reversed(toks):
        RS.reset(t)


@pytest.fixture
def fake(monkeypatch):
    f = FakeLabs()
    monkeypatch.setattr(L, "_call", f)
    monkeypatch.setattr(L, "_time_left_s", lambda: None)
    return f


def _site(**kw):
    d = _detail(template="static-site", members=[{
        "name": "site", "status": "running", "ip": "10.77.0.2", "image": "ghost-lab/static",
        "ports": [{"container": 8080, "host": 20003, "url": "https://labs.example:20003/"}]}])
    d.update(kw)
    return d


def _game(c):
    d = c.sandbox_dir / "game"
    d.mkdir()
    (d / "index.html").write_text("<html><body>game</body></html>")
    return d


# ── 1. labs ─────────────────────────────────────────────────────────────────────────────────────────────────

async def test_1_a_temporary_static_site_deploy_puts_the_folder_into_app(tmp_path, fake, scope):
    c = _ctx(tmp_path)
    scope(c)
    _game(c)
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site()))
    fake.on("PUT", f"/v1/labs/{LAB}/tree", (200, {"entries": 1, "bytes": 30}))
    r = await L.tool_lab(c, action="deploy", lab_id=LAB, params={"folder": "game"})
    assert r.status is OutcomeStatus.OK, str(r)
    put = [x for x in fake.calls if x.method == "PUT"]
    assert len(put) == 1 and put[0].path.endswith("/tree")
    assert put[0].json["member"] == "site" and put[0].json["path"] == "/app"
    assert "DEPLOYED to temporary lab" in r and "https://labs.example:20003/" in r and "`lab http`" in r
    assert not [x for x in fake.calls if x.method == "POST"]          # no kept-app deploy was asked for


async def test_1_a_temporary_lab_of_another_template_is_refused_with_the_road_it_has(tmp_path, fake, scope):
    c = _ctx(tmp_path)
    scope(c)
    _game(c)
    fake.on("GET", f"/v1/labs/{LAB}", (200, _detail()))               # pg-single, a conversation's
    r = await L.tool_lab(c, action="deploy", lab_id=LAB, params={"folder": "game"})
    assert r.status is not OutcomeStatus.OK
    assert "takes no deploy" in r and "cannot be kept" in r and "`lab put`" in r
    assert not [x for x in fake.calls if x.method in ("PUT", "POST")]


async def test_1_a_projects_temporary_lab_is_told_to_keep_first(tmp_path, fake, scope):
    c = _ctx(tmp_path)
    scope(c)
    _game(c)
    fake.on("GET", f"/v1/labs/{LAB}", (200, _detail(owner="project:p1")))
    r = await L.tool_lab(c, action="deploy", lab_id=LAB, params={"folder": "game"})
    assert "takes no deploy" in r and "`lab keep`" in r and "cannot be kept" not in r


async def test_1_a_kept_or_unlabelled_lab_goes_the_old_way(tmp_path, fake, scope):
    """No `lifetime: disposable` (a kept lab, an older host) → the host's deploy route, as before."""
    c = _ctx(tmp_path)
    scope(c)
    _game(c)
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site(lifetime="kept")))
    await L.tool_lab(c, action="deploy", lab_id=LAB, params={"folder": "game"})
    assert not [x for x in fake.calls if x.path.endswith("/tree")]
    assert [x for x in fake.calls if x.method in ("POST", "PUT") and "deploy" in x.path]


async def test_1_a_failed_put_is_the_deploys_answer(tmp_path, fake, scope):
    c = _ctx(tmp_path)
    scope(c)
    _game(c)
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site()))
    fake.on("PUT", f"/v1/labs/{LAB}/tree", (500, {"error": "boom", "message": "disk full"}))
    r = await L.tool_lab(c, action="deploy", lab_id=LAB, params={"folder": "game"})
    assert r.status is not OutcomeStatus.OK and "DEPLOYED" not in r


@pytest.mark.parametrize("path,noted", [("/workspace/site", True), ("/usr/share/nginx/html", True), ("/www", True),
                                        ("/app", False), ("/app/", False), ("/app/minecraft", False),
                                        ("/apple", True)])
async def test_1_a_put_outside_app_is_said_to_be_unserved(tmp_path, fake, scope, path, noted):
    c = _ctx(tmp_path)
    scope(c)
    _game(c)
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site()))
    fake.on("PUT", f"/v1/labs/{LAB}/tree", (200, {"entries": 1, "bytes": 30}))
    r = await L.tool_lab(c, action="put", lab_id=LAB, member="site", sandbox_path="game", path=path)
    assert r.status is OutcomeStatus.OK
    assert ("serves /app only" in r) is noted, str(r)


async def test_1_a_single_file_put_gets_the_note_and_other_templates_never(tmp_path, fake, scope):
    c = _ctx(tmp_path)
    scope(c)
    (c.sandbox_dir / "a.txt").write_text("x")
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site()))
    fake.on("PUT", f"/v1/labs/{LAB}/files", (200, {"bytes": 1}))
    r = await L.tool_lab(c, action="put", lab_id=LAB, member="site", sandbox_path="a.txt", path="/tmp/a.txt")
    assert "serves /app only" in r
    fake.on("GET", f"/v1/labs/{LAB}", (200, _detail()))
    r = await L.tool_lab(c, action="put", lab_id=LAB, member="db", sandbox_path="a.txt", path="/tmp/a.txt")
    assert "serves /app only" not in r


async def test_1_a_failed_put_gets_no_note(tmp_path, fake, scope):
    c = _ctx(tmp_path)
    scope(c)
    _game(c)
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site()))
    fake.on("PUT", f"/v1/labs/{LAB}/tree", (500, {"error": "boom", "message": "x"}))
    r = await L.tool_lab(c, action="put", lab_id=LAB, member="site", sandbox_path="game", path="/www")
    assert "serves /app only" not in r


@pytest.mark.parametrize("det,want,never", [
    (_site(), "`lab deploy` (params.folder) copies a folder into /app", "`lab keep`"),
    (_site(owner="project:p1"), "`lab keep` (params.app {name}) first makes it a permanent app", None),
    (_detail(), "takes no deploy and cannot be kept", "`lab keep`"),
    (_detail(owner="project:p1"), "`lab keep` (params.app {name}) makes it permanent, then `lab deploy`", None),
])
async def test_1_create_says_what_this_lab_can_do(tmp_path, fake, scope, monkeypatch, det, want, never):
    async def _no_sleep(*_a, **_k):
        return None
    c = _ctx(tmp_path)
    scope(c)
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    fake.on("POST", "/v1/labs", (201, det))
    fake.on("GET", "/v1/health", (200, {"host_id": "host-abc"}))
    fake.on("GET", f"/v1/labs/{LAB}", (200, det))
    r = await L.tool_lab(c, action="create", template=det["template"])
    assert want in r, str(r)
    if never:
        assert never not in r


@pytest.mark.parametrize("owner,want", [("conversation:conv1", "this conversation's temporary lab"),
                                        ("leaf:abc", "a lab of leaf:abc"), ("", "a lab of no project")])
async def test_1_keep_refusal_says_whose_lab_it_is(tmp_path, fake, scope, owner, want):
    c = _ctx(tmp_path)
    scope(c)
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site(owner=owner)))
    r = await L.tool_lab(c, action="keep", lab_id=LAB, params={"app": {"name": "game"}})
    assert want in r and "only a project's lab can be kept" in r and "`lab deploy` (params.folder)" in r
    assert "belongs to" not in r


# ── 2. measurement claims ───────────────────────────────────────────────────────────────────────────────────

from ghost_agent.core import code_claims as CC  # noqa: E402


@pytest.mark.parametrize("reply,claim", [
    ("the flame pixels are measurable in the screenshot", "pixels are measurable"),
    ("Gradient confirmed on a pixel-level check.", "pixel-level check"),
    ("A pixel scan confirms the cow is there.", "pixel scan confirm"),
    ("measured on the screenshot: 776 warm pixels", "measured on the screenshot"),
    ("It renders and looks right.", ""),
    ("I could not run a pixel-level check.", ""),
    ("No pixels were measured on the screen.", ""),
])
def test_2_claims_measurement(reply, claim):
    assert CC.claims_measurement(reply) == claim


@pytest.mark.parametrize("content,bad", [
    # no claim sentence given: a zero beside a non-zero count does not stand (review r2; see test_r2_*)
    ("EXIT CODE: 0\norange flame pixels above hotbar: 0\nwarm-lit pixels near pillar: 776", ""),
    ("found 0 red pixels", "zero"),
    ("[2] FAIL evaluate readPixels: TypeError: App.game.scene is null", "failed"),
    ("EXIT CODE: 1\npixels: 12", "failed"),
    ("EXIT CODE: 0\ncow pixels: 10917", ""),
    ("pixels: 0.5 ratio\npixels = 40", ""),
    ("EXIT CODE: 0\n10 pixels, 0\nother", ""),
])
def test_2_last_pixel_measurement(content, bad):
    m = CC.last_pixel_measurement([{"name": "execute", "content": content}])
    assert m is not None and m["bad"] == bad, m


def test_2_the_last_measurement_decides_and_vision_is_not_one():
    tr = [{"name": "execute", "content": "flame pixels: 0"}, {"name": "execute", "content": "flame pixels: 51"}]
    assert CC.last_pixel_measurement(tr)["bad"] == ""
    tr = [{"name": "execute", "content": "flame pixels: 51"}, {"name": "execute", "content": "flame pixels: 0"}]
    assert CC.last_pixel_measurement(tr)["bad"] == "zero"
    assert CC.last_pixel_measurement([{"name": "vision_analysis", "content": "0 pixels"}]) is None
    assert CC.last_pixel_measurement([{"name": "execute", "content": "x: 0", "_synthetic": True}]) is None
    assert CC.last_pixel_measurement([{"name": "execute", "content": "no measurement here"}]) is None


def test_2_the_note():
    r = "the flame pixels are measurable in the screenshot"
    n = CC.measurement_contradiction_note(r, [{"name": "execute", "content": "flame pixels above hotbar: 0"}])
    assert "Not backed by a measurement" in n and "counted zero" in n and "flame pixels above hotbar: 0" in n
    n = CC.measurement_contradiction_note(r, [])
    assert "no tool measured pixels this turn" in n
    n = CC.measurement_contradiction_note(r, [{"name": "execute", "content": "EXIT CODE: 2\npixels: 3"}])
    assert "failed" in n
    assert CC.measurement_contradiction_note(r, [{"name": "execute", "content": "flame pixels: 51"}]) == ""
    assert CC.measurement_contradiction_note("It works.", []) == ""


def test_2_and_5_ride_their_own_footer_on_both_delivery_paths():
    """Live 12-15 08:06: riding `screen_contradiction_footer` made a localhost note book the turn as a screen
    contradiction (outcome=failed). The notes have their own function and flag."""
    from ghost_agent.core.agent import claim_notes_footer as F, screen_contradiction_footer as S
    f, failed = F("the flame pixels are measurable", [{"name": "execute", "content": "flame pixels: 0"}])
    assert "Not backed by a measurement" in f and failed is True
    f, failed = F("Open it at http://localhost:8100/ now.", [{"name": "run", "content": "ok"}])
    assert "opens only on the agent's own machine" in f and failed is False
    assert S("Open it at http://localhost:8100/ now.", [{"name": "run", "content": "ok"}]) == ""
    assert F("x" + f, [{"name": "run", "content": "ok"}]) == ("", False)
    assert F("", []) == ("", False)
    import ast
    import inspect
    import ghost_agent.core.agent as A
    tree = ast.parse(inspect.getsource(A))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "claim_notes_footer"]
    assert len(calls) == 2                                              # the plain and the streamed path
    # a measurement failure books the outcome: plain path sets verifier_backfill, stream sets the screen flag pair
    ifs = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.If)
           and ast.unparse(n.test) in ("_cn_failed and (not _sc_note) and (not (isinstance(verifier_backfill, tuple) and len(verifier_backfill) > 1 and (verifier_backfill[1] == UNVERIFIED_MUTATION_REASON)))", "_cn_failed_s and (not _screen_contradicted_stream)")]
    assert len(ifs) == 2 and all("MEASUREMENT_UNBACKED_REASON" in t for t in ifs)
    # and a local-link-only note books nothing
    assert all("_cn_failed" in t.split(":")[0] for t in ifs)


# ── 3. checklist ────────────────────────────────────────────────────────────────────────────────────────────

from ghost_agent.tools import checklist as K  # noqa: E402


@pytest.fixture
def kctx(tmp_path):
    sysd = tmp_path / "sys"
    (sysd / "memory").mkdir(parents=True)
    return SimpleNamespace(memory_dir=str(sysd / "memory"), current_project_id=None)


def _items(ctx, *checks):
    import asyncio
    asyncio.run(K.tool_checklist(ctx, action="set",
                                 items=[{"title": f"t{i}", "check": c} for i, c in enumerate(checks)]))


def _rid(v):
    from ghost_agent.utils.logging import request_id_context
    return request_id_context.set(v)


def test_3_an_exact_check_run_by_hand_records_the_item(kctx):
    from ghost_agent.utils.logging import conversation_key_context
    t0 = conversation_key_context.set("c-xq")
    t = _rid("rq-xq1")
    try:
        _items(kctx, "python3 t.py a", "python3 t.py b")
        assert K.note_check_ran(kctx, "python3   t.py a", "EXIT CODE: 0\nok") == [1]
        d = K.load(kctx)
        assert [i["status"] for i in d["items"]] == ["passed", "open"]
        assert K.note_check_ran(kctx, "python3 t.py b", "EXIT CODE: 1\nfail") == [2]
        assert K.load(kctx)["items"][1]["status"] == "failed"
        assert K.note_check_ran(kctx, "python3 t.py", "EXIT CODE: 0") == []          # not the item's command
        assert K.note_check_ran(kctx, "python3 t.py a", "no exit line") == []
        assert K.note_check_ran(kctx, "", "EXIT CODE: 0") == []
    finally:
        from ghost_agent.utils.logging import request_id_context
        request_id_context.reset(t)
        conversation_key_context.reset(t0)


def test_3_a_stale_only_line_once_per_request_and_open_or_failed_every_time(kctx):
    from ghost_agent.utils.logging import conversation_key_context, request_id_context
    t0 = conversation_key_context.set("c-xq2")
    try:
        _items(kctx, "python3 t.py a")
        K.note_check_ran(kctx, "python3 t.py a", "EXIT CODE: 0")
        K.note_code_changed(kctx, ["app.js"])
        t = _rid("rq-a")
        try:
            first = K.status_line(kctx)
            assert "passed before a later code change" in first and "`checklist check`" in first
            assert K.status_line(kctx) == ""
        finally:
            request_id_context.reset(t)
        t = _rid("rq-b")
        try:
            assert "passed before a later code change" in K.status_line(kctx)       # a new request sees it once
            K.note_check_ran(kctx, "python3 t.py a", "EXIT CODE: 3")
            assert "✗" in K.status_line(kctx) and "✗" in K.status_line(kctx)     # failed: every batch
        finally:
            request_id_context.reset(t)
    finally:
        conversation_key_context.reset(t0)


def test_3_the_stale_memo_is_bounded(kctx):
    from ghost_agent.utils.logging import conversation_key_context, request_id_context
    t0 = conversation_key_context.set("c-xq3")
    try:
        _items(kctx, "python3 t.py a")
        K.note_check_ran(kctx, "python3 t.py a", "EXIT CODE: 0")
        K.note_code_changed(kctx, ["app.js"])
        for i in range(K._STALE_SHOWN_MAX + 20):
            t = _rid(f"rq-{i}")
            K.status_line(kctx)
            request_id_context.reset(t)
        assert len(K._STALE_SHOWN) <= K._STALE_SHOWN_MAX
    finally:
        conversation_key_context.reset(t0)


def test_3_the_dispatch_loop_records_an_execute_run():
    import ast
    import inspect
    import ghost_agent.core.agent as A
    src = inspect.getsource(A)
    tree = ast.parse(src)
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.If) and ast.unparse(n.test) == "fname == 'execute'"
            and "_cl_ran(self.context" in ast.unparse(n)]
    assert hits and "'command'" in ast.unparse(hits[0])


# ── 4 + 8. browser ─────────────────────────────────────────────────────────────────────────────────────────

def test_4_screenshot_of_an_own_page_says_it_was_loaded_anew():
    from ghost_agent.tools import browser as B
    assert "FRESH LOAD" in B._fresh_load_line({"url": "http://127.0.0.1:8100/"})
    assert B._fresh_load_line({"url": "https://www.postgresql.org/docs/"}) == ""
    assert B._fresh_load_line({}) == "" and B._fresh_load_line(None) == ""


@pytest.mark.parametrize("err,want", [
    ('waiting for locator("#overlay.hidden") to be visible\n 14 × locator resolved to hidden <div id="overlay">',
     "the element is on the page but hidden"),
    ('waiting for locator("#go") to be enabled\n locator resolved to <button disabled>',
     "never reached the state waited for"),
    ('waiting for locator("#nope")', "the page has no such element"),
])
def test_8_a_hidden_element_is_not_a_missing_one(err, want):
    from ghost_agent.tools import browser_support as BS
    hit = next((label for pat, label in BS._PAGE_OUTCOMES if __import__("re").search(pat, err)), "")
    assert want in hit


# ── 5. localhost ────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply,tools,noted", [
    ("Open it at **http://localhost:8100/** now.", [{"name": "run"}], True),
    ("Serving at http://localhost:8100/ now.", [{"name": "run"}], False),   # operator 12-15: not offered to the owner
    ("have a look: http://127.0.0.1:8100/index.html", [{"name": "lab"}], True),
    ("open it at http://localhost:8100/ and https://box.example.ts.net:20003/", [{"name": "run"}], False),
    ("open it at http://localhost:8100/", [{"name": "execute"}], False),            # nothing was served
    ("see /api/download/game.zip", [{"name": "run"}], False),
    ("no link at all", [{"name": "run"}], False),
])
def test_5_local_link_note(reply, tools, noted):
    n = CC.local_link_note(reply, tools)
    assert bool(n) is noted
    if noted:
        assert "opens only on the agent's own machine" in n and "lab" in n


# ── 6 + 8. vision ───────────────────────────────────────────────────────────────────────────────────────────

def test_6_the_third_problem_look_of_a_request_says_measure(monkeypatch):
    from ghost_agent.tools import vision as V
    from ghost_agent.utils.logging import request_id_context
    V._PROBLEM_LOOKS.clear()
    t = request_id_context.set("rq-v")
    try:
        assert [V._count_problem_look() for _ in range(3)] == [1, 2, 3]
    finally:
        request_id_context.reset(t)
    t = request_id_context.set("rq-w")
    try:
        assert V._count_problem_look() == 1                                  # per request
    finally:
        request_id_context.reset(t)
    assert V._count_problem_look() == 0                                      # no request id: never counts
    assert V.REPEAT_NO_LOOKS == 3


def test_6_the_note_sits_in_the_problem_branch():
    """AST: inside `if _shows_problem(analysis):` the count is taken, and an `if _n_no >= REPEAT_NO_LOOKS:` adds
    the measure note; the verdict is logged before that branch, in the same body."""
    import ast
    import inspect
    from ghost_agent.tools import vision as V
    tree = ast.parse(inspect.getsource(V))
    branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                  and ast.unparse(n.test) == "_shows_problem(analysis)" and "_count_problem_look" in ast.unparse(n))
    inner = [n for n in ast.walk(branch) if isinstance(n, ast.If) and ast.unparse(n.test) == "_n_no >= REPEAT_NO_LOOKS"]
    assert inner and "MEASURE the state instead" in ast.unparse(inner[0].body[0])
    parent = next(n for n in ast.walk(tree) if hasattr(n, "body") and isinstance(n.body, list) and branch in n.body)
    logged = [i for i, st in enumerate(parent.body) if "_log_verdict(target, analysis)" in ast.unparse(st)]
    assert logged and logged[0] < parent.body.index(branch)


def test_8_the_verdict_is_logged(monkeypatch):
    from ghost_agent.tools import vision as V
    seen = []
    monkeypatch.setattr(V, "pretty_log", lambda *a, **k: seen.append(a))
    V._log_verdict("shot.png", 'x {"answer": "NO", "confidence": 0.9, "evidence": "no flame", '
                               '"shows_problem": true}')
    assert seen and "verify_ui answer — NO" in seen[0][1] and "no flame" in seen[0][1] and "shot.png" in seen[0][1]
    V._log_verdict("s", "not json")                                          # never raises


# ── 7. a file that ends early ───────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("err", ["SyntaxError: Unexpected end of input", "SyntaxError: unexpected EOF while parsing",
                                 "SyntaxError: '(' was never closed"])
def test_7_an_end_of_input_error_offers_the_append_road(err):
    from ghost_agent.tools import file_system as FS
    rec = next(r for pat, r in FS._SYNTAX_FIX_RECIPES if pat in err.lower())
    assert rec is FS._PART_ONE_RECIPE and "append=true" in rec and "more_parts=true" in rec


def test_7_other_errors_keep_their_recipe():
    from ghost_agent.tools import file_system as FS
    assert not any(pat in "syntaxerror: unexpected token '}'" for pat, r in FS._SYNTAX_FIX_RECIPES
                   if r is FS._PART_ONE_RECIPE)


# ── 8. the narrator ─────────────────────────────────────────────────────────────────────────────────────────

def test_8_the_narrator_sees_more_of_the_arguments_and_is_told_to_describe_the_step():
    from ghost_agent.core import progress as P
    acts = "goto http://127.0.0.1:8100/ · click #play · evaluate App.game.animals.map(a => a.y) · screenshot"
    shown = P.shown_calls([{"tool": "browser", "args": {"operation": "interact", "actions": acts}, "result": "ok"}])
    assert "evaluate App.game.animals" in shown[0]["args"]
    p = P.build_prompt("deploy minecraft to the lab", "", [{"tool": "lab", "args": {"action": "http"}, "result": "200"}])
    assert "not from the user's request" in p and "not a deploy or an edit" in p


# ── review r1 ───────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("content,bad", [
    ("red pixels: 1234, black pixels: 9, errors: 0", ""),                        # MAJOR: a later `: 0`
    ("changed pixels vs baseline: 0", ""),                                       # a zero difference passes
    ("diff pixels: 0", ""),
    ("orange pixels above hotbar: 0", "zero"),
    ("cow pixels: 10917\nTypeError: x is null (in the logger)", ""),             # an error off the pixel line
    ("pixel probe: TypeError: App.game.scene is null", "failed"),
])
def test_r1_the_zero_is_the_labelled_count(content, bad):
    m = CC.last_pixel_measurement([{"name": "execute", "content": content}])
    assert m is not None and m["bad"] == bad, (content, m)


def test_r1_only_a_tool_that_ran_something_measures():
    assert CC.last_pixel_measurement([{"name": "file_system", "content": "const pixels = 0;"}]) is None
    assert CC.last_pixel_measurement([{"name": "browser", "content": "flame pixels: 0"}])["bad"] == "zero"
    assert CC.last_pixel_measurement([{"name": "lab", "content": "flame pixels: 0"}])["bad"] == "zero"


@pytest.mark.parametrize("reply", [
    "The server listens on http://localhost:8080 inside the container.",
    "Run it, then `curl http://localhost:8100/` to see the page.",
    "```\napp.listen(3000) // http://localhost:3000\n```",
])
def test_r1_a_local_link_that_is_not_offered_gets_no_note(reply):
    assert CC.local_link_note(reply, [{"name": "run"}]) == ""


def test_r1_a_failed_execute_saying_exit_0_records_failed(kctx):
    from ghost_agent.utils.logging import conversation_key_context
    t0 = conversation_key_context.set("c-xq-r1")
    try:
        _items(kctx, "python3 t.py a")
        assert K.note_check_ran(kctx, "python3 t.py a", "EXIT CODE: 0\nok", "failed") == [1]
        assert K.load(kctx)["items"][0]["status"] == "failed"
        K.note_check_ran(kctx, "python3 t.py a", "EXIT CODE: 0\nok", "ok")
        assert K.load(kctx)["items"][0]["status"] == "passed"
    finally:
        conversation_key_context.reset(t0)


async def test_r1_a_config_put_is_not_noted(tmp_path, fake, scope):
    c = _ctx(tmp_path)
    scope(c)
    (c.sandbox_dir / "default.conf").write_text("server {}")
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site()))
    fake.on("PUT", f"/v1/labs/{LAB}/files", (200, {"bytes": 9}))
    r = await L.tool_lab(c, action="put", lab_id=LAB, member="site", sandbox_path="default.conf",
                         path="/etc/nginx/conf.d/default.conf")
    assert "serves /app only" not in r


async def test_r1_the_temporary_deploy_honours_deployignore_and_reads_the_lab_once(tmp_path, fake, scope):
    import base64
    import io
    import tarfile
    c = _ctx(tmp_path)
    scope(c)
    d = _game(c)
    (d / "notes.md").write_text("private draft")
    (d / ".deployignore").write_text("notes.md\n")
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site()))
    fake.on("PUT", f"/v1/labs/{LAB}/tree", (200, {"entries": 1, "bytes": 30}))
    r = await L.tool_lab(c, action="deploy", lab_id=LAB, params={"folder": "game"})
    assert r.status is OutcomeStatus.OK
    put = [x for x in fake.calls if x.method == "PUT"][0]
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(put.json["archive_b64"]))) as t:
        names = {m.name for m in t}
    assert any(n.endswith("index.html") for n in names) and not any(n.endswith("notes.md") for n in names)
    assert len([x for x in fake.calls if x.method == "GET"]) == 1


# ── review r2 ───────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("content,about,bad", [
    ("0 pixels differ", "", ""),
    ("0 pixels changed vs baseline", "", ""),
    ("red pixels: 1234, green pixels: 0", "the cow check", ""),             # another colour's zero
    ("orange flame pixels above hotbar: 0\nwarm-lit pixels near pillar: 776", "the flame pixels are measurable", "zero"),
    ("flame pixels: 532\n  12: const pixels = 0;", "", ""),                  # a printed source line
    ("flame pixels: 0", "", "zero"),
])
def test_r2_which_zero_stands(content, about, bad):
    m = CC.last_pixel_measurement([{"name": "execute", "content": content}], about)
    assert m is not None and m["bad"] == bad, (content, m)


def test_r2_the_claims_own_sentence_decides():
    tr = [{"name": "execute", "content": "orange flame pixels above hotbar: 0\nwarm-lit pixels near pillar: 776"}]
    assert CC.measurement_contradiction_note("Done. The flame pixels are measurable in the screenshot.", tr)
    assert CC.measurement_contradiction_note("Done. The pillar pixels are measurable in the screenshot.", tr) == ""


def test_r2_a_lookalike_host_is_not_local():
    assert CC.local_link_note("go to https://localhost.example.com/", [{"name": "run"}]) == ""


async def test_r2_the_temporary_deploy_names_what_it_left_out(tmp_path, fake, scope):
    c = _ctx(tmp_path)
    scope(c)
    d = _game(c)
    (d / "notes.md").write_text("draft")
    (d / ".deployignore").write_text("notes.md\n")
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site()))
    fake.on("PUT", f"/v1/labs/{LAB}/tree", (200, {"entries": 1, "bytes": 30}))
    r = await L.tool_lab(c, action="deploy", lab_id=LAB, params={"folder": "game"})
    assert "Left out:" in r and "notes.md" in r


# ── live 12-15 ──────────────────────────────────────────────────────────────────────────────────────────────

def test_live_a_reply_that_already_says_it_gets_no_local_note():
    r = "In-sandbox link: http://127.0.0.1:8101/ — but for your phone you'll need to publish it on the tailnet."
    assert CC.local_link_note(r, [{"name": "run"}]) == ""


@pytest.mark.parametrize("owner,told", [("conversation:conv1", True), ("project:p1", False)])
async def test_live_the_temporary_deploy_says_it_cannot_be_kept(tmp_path, fake, scope, owner, told):
    c = _ctx(tmp_path)
    scope(c)
    _game(c)
    fake.on("GET", f"/v1/labs/{LAB}", (200, _site(owner=owner)))
    fake.on("PUT", f"/v1/labs/{LAB}/tree", (200, {"entries": 1, "bytes": 30}))
    r = await L.tool_lab(c, action="deploy", lab_id=LAB, params={"folder": "game"})
    assert ("do not offer to keep it" in r) is told
