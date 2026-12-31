"""§4UD — the mood on the clients (review findings F10, F11, F12, F15, W1, W4).

What reaches the handheld of the agent's mood, and what it does when nothing does:

* ``/api/health`` sends the manner's level and end, the hold's end, ONE label for the look (``face``) and
  ``problem`` when the state file was unreadable;
* three polls in a row without a usable block: the face is told neutral and the words say "mood unknown";
* the end of a turn and a recorded thumb trigger one extra health read.

The classic web page showed the same mood through its own status.js; it went in §5CB with its tests.
"""
import ast
import asyncio
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_HANDHELD = _ROOT / "interface" / "externals" / "clockwork_ghost"

sys.path.insert(0, str(_HANDHELD))
try:
    import agentapi
    import devstatus
finally:
    sys.path.pop(0)




def _client_tree():
    return ast.parse(((_ROOT / "interface/externals/clockwork_ghost") / "client.py").read_text(encoding="utf-8"))


def _window_methods(tree, *names):
    """The named methods of the handheld's window, executed without PyQt6 (not
    installed here; the client runs on the device)."""
    found = [n for cls in tree.body if isinstance(cls, ast.ClassDef) for n in cls.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    assert sorted(n.name for n in found) == sorted(names)
    return ast.Module(body=found, type_ignores=[])


# ── node: status.js as the browser loads it ─────────────────────────────────


# ── W1 / W4: one look, and the words name the look ──────────────────────────

# (payload, look, words) — the expected column keeps "both sides wrong the same way" out


# ── F11: a mood nobody has heard of for three polls is not shown ────────────


_CALM = {"label": "calm", "intensity": 1, "face": "calm"}
_RESTS = {"label": "neutral", "intensity": 0, "rest": "calm", "face": "content"}


def test_the_interface_proxy_passes_a_retract_through_unchanged():
    """The real ``feedback_proxy``: it forwards the body as sent and has no signal list of its own."""
    os.environ.setdefault("GHOST_API_KEY", "test-ghost-key")
    from unittest.mock import AsyncMock, patch
    import interface.server as server
    from fastapi.testclient import TestClient
    resp = MagicMock(status_code=200, text="raw")
    resp.json = MagicMock(return_value={"ok": True, "retracted": True, "why": ""})
    upstream = MagicMock()
    upstream.request = AsyncMock(return_value=resp)
    body = b'{"request_id": "r1", "signal": "retract:positive", "source": "web"}'
    with patch.object(server, "_get_http_client", return_value=upstream):
        r = TestClient(server.app).post("/api/feedback", content=body, headers={
            "Content-Type": "application/json", "X-Ghost-Key": server.GHOST_API_KEY})
    assert r.status_code == 200 and r.json() == {"ok": True, "retracted": True, "why": ""}
    args, kwargs = upstream.request.call_args
    assert args[0] == "POST" and args[1].endswith("/api/feedback") and kwargs["content"] == body


# ── the handheld ────────────────────────────────────────────────────────────

class _Resp:
    def __init__(self, body, code=200):
        self.status_code, self._b = code, body

    def json(self):
        if self._b == "NOT JSON":
            raise ValueError("no json")
        return self._b


class _Http:
    """An ``httpx.AsyncClient`` double: every get/post answers with the next scripted body."""

    def __init__(self, *bodies, **_kw):
        self.bodies, self.calls = list(bodies), []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def _next(self, url):
        self.calls.append(url)
        body = self.bodies.pop(0) if len(self.bodies) > 1 else self.bodies[0]
        if body == "DOWN":
            raise ConnectionError("connect")
        return body if isinstance(body, _Resp) else _Resp(body)

    async def get(self, url, headers=None):
        return await self._next(url)

    async def post(self, url, json=None, headers=None):
        return await self._next(url)


def test_the_handheld_drops_a_look_nobody_confirmed_for_three_polls():
    """Same scenario as the web page's, on `MoodWatch`: fails where a failed poll keeps the look for ever."""
    watch = agentapi.MoodWatch()
    http = _Http({"mood": _CALM}, "DOWN", {"status": "ok"}, {"mood": {"label": "calm", "intensity": "1"}},
                 _Resp({}, 500), "NOT JSON", {"mood": _RESTS}, ["not", "a", "dict"])
    seen = []
    for _ in range(8):
        seen.append(watch.step(asyncio.run(agentapi.fetch_mood_view(http, "http://a", "k"))))
    assert seen == [(("calm", 1), "calm, 1 of 3"), (("calm", 1), "calm, 1 of 3"), (("calm", 1), "calm, 1 of 3"),
                    (("neutral", 0), "mood unknown"), (("neutral", 0), "mood unknown"),
                    (("neutral", 0), "mood unknown"), (("content", "rest"), "rests content"),
                    (("content", "rest"), "rests content")]
    assert all(url == "http://a/api/health" for url in http.calls)
    fresh = agentapi.MoodWatch()
    assert [fresh.step(None) for _ in range(3)] == [(None, ""), (None, ""), (("neutral", 0), "mood unknown")]


def test_the_handhelds_status_line_carries_the_mood_in_words():
    """F11 (b)(c): the handheld had no surface for the mood but the face. The words go first on the status
    line (rich text: escaped), cut before they can push the chips, and nothing is added for no words."""
    kw = dict(ok="#ok", danger="#bad", dim="#dim")
    plain = devstatus.status_html(True, 76, 60, "discharging", "10:30 AM", **kw)
    assert devstatus.status_html(True, 76, 60, "discharging", "10:30 AM", mood="", **kw) == plain
    got = devstatus.status_html(True, 76, 60, "discharging", "10:30 AM", mood="rests calm", **kw)
    assert got == "<span style='color:#dim; font-size:13px;'>rests calm</span>&nbsp;&nbsp;&nbsp;" + plain
    hostile = devstatus.status_html(True, 76, 60, "discharging", "t", mood="<img src=x> & 'q'", **kw)
    assert "<img" not in hostile and "&lt;img src=x&gt; &amp; &#x27;q&#x27;" in hostile
    long = devstatus.status_html(True, 76, 60, "discharging", "t", mood="m" * 200 + "\n\tz", **kw)
    assert "m" * (devstatus.MOOD_WORDS_MAX - 1) + "…<" in long and "m" * devstatus.MOOD_WORDS_MAX not in long


def _window(*names, **ns):
    """The named methods of the handheld's window run without PyQt6 (the mood-tesseract tests' harness)."""
    scope = {"agentapi": agentapi, "asyncio": asyncio, "AGENT_BASE": "http://a", "GHOST_API_KEY": "k",
             "MOOD_POLL_S": 25, "MOOD_REFRESH_DELAY_S": 0, "print": lambda *a, **k: None, **ns}
    exec(compile(_window_methods(_client_tree(), *names), "client.py", "exec"), scope)
    return scope


def _mood_window(http, face=True):
    told, drawn = [], []
    scope = _window("_mood_once", "_mood_read", "refresh_mood", "mood_loop",
                    httpx=SimpleNamespace(AsyncClient=lambda **_kw: http))
    win = SimpleNamespace(_mood_watch=agentapi.MoodWatch(), _mood_words="", _mood_refresh_due=False,
                          _mood_reading=False, _mood_again=False)
    win._mood_read = lambda: scope["_mood_read"](win)
    win.web_face = (SimpleNamespace(set_agent_mood=lambda *look: told.append(look)) if face
                    else SimpleNamespace(set_agent_mood=lambda *look: (_ for _ in ()).throw(RuntimeError("no view"))))
    win.update_stats = lambda: drawn.append(win._mood_words)
    win._mood_once = lambda: scope["_mood_once"](win)
    win.refresh_mood = lambda: scope["refresh_mood"](win)
    return scope, win, told, drawn


def test_the_handheld_client_feeds_the_face_and_the_status_line_from_one_read():
    http = _Http({"mood": _CALM}, "DOWN", "DOWN", "DOWN", {"mood": {"label": "neutral", "intensity": 0,
                                                                     "problem": "state.json unreadable"}})
    scope, win, told, drawn = _mood_window(http)

    async def five():
        for _ in range(5):
            await win._mood_once()
    asyncio.run(five())
    assert told == [("calm", 1), ("calm", 1), ("calm", 1), ("neutral", 0), ("neutral", 0)]
    assert drawn == ["calm, 1 of 3", "mood unknown", "mood unreadable"]         # redrawn only when the words change

    # animations off / a face that cannot take it: the words still arrive
    scope, win, told, drawn = _mood_window(_Http({"mood": _RESTS}), face=False)
    asyncio.run(win._mood_once())
    assert drawn == ["rests content"]

    # a transport that cannot even be opened is one poll without a mood, not a dead loop
    def boom(**_kw):
        raise OSError("no network stack")
    scope = _window("_mood_read", httpx=SimpleNamespace(AsyncClient=boom))
    win = SimpleNamespace(_mood_watch=agentapi.MoodWatch(), _mood_words="", update_stats=lambda: None,
                          web_face=SimpleNamespace(set_agent_mood=lambda *a: None))
    asyncio.run(scope["_mood_read"](win))
    assert win._mood_watch.misses == 1


def test_the_handheld_reads_the_mood_once_more_at_the_end_of_a_turn():
    """F11 (d) on the handheld: several triggers inside the wait share one read; with the mood poll switched
    off there is none."""
    http = _Http({"mood": _CALM})
    scope, win, told, _drawn = _mood_window(http)

    async def turn():
        for _ in range(4):
            win.refresh_mood()
        assert win._mood_refresh_due is True
        for _ in range(6):
            await asyncio.sleep(0)
        first = len(http.calls)
        win.refresh_mood()
        for _ in range(6):
            await asyncio.sleep(0)
        return first, len(http.calls)
    assert asyncio.run(turn()) == (1, 2) and told == [("calm", 1), ("calm", 1)]

    scope["MOOD_POLL_S"] = 0
    http.calls.clear()

    async def off():
        win.refresh_mood()
        for _ in range(6):
            await asyncio.sleep(0)
    asyncio.run(off())
    assert http.calls == [] and win._mood_refresh_due is False


class _SlowHttp:
    """Each GET waits for its own release, so a test decides the order the answers arrive in."""

    def __init__(self):
        self.gates, self.open, self.most = [], 0, 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def get(self, url, headers=None):
        fut = asyncio.get_running_loop().create_future()
        self.gates.append(fut)
        self.open += 1
        self.most = max(self.most, self.open)
        try:
            body = await fut
        finally:
            self.open -= 1
        if body == "DOWN":
            raise ConnectionError("connect")
        return _Resp({"mood": body})


async def _spin():
    for _ in range(8):
        await asyncio.sleep(0)


def test_the_handheld_reads_the_mood_one_read_at_a_time():
    """R2-6 on the handheld. Fails with two reads in flight (the slow poll's old mood lands last), and
    where a burst against a dead agent counts as three missed polls."""
    http = _SlowHttp()
    scope, win, told, drawn = _mood_window(http)

    async def race():
        poll = asyncio.ensure_future(win._mood_once())          # the 25 s poll, slow
        await _spin()
        extra = [asyncio.ensure_future(win._mood_once()) for _ in range(3)]   # the turn ended meanwhile
        await _spin()
        assert len(http.gates) == 1                              # nobody asked beside the read in flight
        http.gates[0].set_result({"label": "irritable", "intensity": 2})      # the mood from BEFORE the turn
        await _spin()
        assert len(http.gates) == 2 and win._mood_words == "irritable, 2 of 3"
        http.gates[1].set_result({"label": "cheerful", "intensity": 3})
        await asyncio.gather(poll, *extra)
    asyncio.run(race())
    assert told == [("irritable", 2), ("cheerful", 3)] and win._mood_words == "cheerful, 3 of 3"
    assert http.most == 1 and (win._mood_reading, win._mood_again) == (False, False)

    async def outage():
        poll = asyncio.ensure_future(win._mood_once())
        await _spin()
        extra = [asyncio.ensure_future(win._mood_once()) for _ in range(3)]
        await _spin()
        http.gates[2].set_result("DOWN")
        await asyncio.gather(poll, *extra)
    asyncio.run(outage())
    assert len(http.gates) == 3 and win._mood_watch.misses == 1 and win._mood_words == "cheerful, 3 of 3"


NOTE = "Your set mood holds until 04:00 — this thumb is saved but doesn't move the mood."


@pytest.mark.parametrize("body,want", [
    ({"ok": True, "mood_note": NOTE}, (True, NOTE)),
    ({"ok": True, "mood_note": "  spaced  "}, (True, "spaced")),
    ({"ok": True}, (True, "")), ({"ok": True, "mood_note": 7}, (True, "")),
    ({"ok": True, "mood_note": None}, (True, "")), ("NOT JSON", (True, "")), (["x"], (True, "")),
])
def test_the_agents_note_comes_back_with_a_recorded_thumb(body, want):
    async def no_sleep(_s):
        return None
    got = asyncio.run(agentapi.send_feedback(_Http(_Resp(body)), "http://a", "k", "r1", "positive", sleep=no_sleep))
    assert got == want


def test_the_handheld_takes_the_lit_thumb_back_when_it_is_pressed_again():
    """R2-11 on the handheld: the chip that is lit, pressed again, sends the retract and goes dark; the
    other chip still switches; a note makes it a (re)label, never a retract."""
    async def no_sleep(_s):
        return None
    for sig in ("retract:positive", "retract:negative"):
        http = _Http(_Resp({"ok": True, "retracted": True}))
        assert asyncio.run(agentapi.send_feedback(http, "http://a", "k", "r1", sig, sleep=no_sleep)) == (True, "")
    for bad in ("retract", "retract:", "retract:up", "Positive", ""):
        assert asyncio.run(agentapi.send_feedback(_Http({}), "http://a", "k", "r1", bad, sleep=no_sleep)) == \
            (False, "bad signal")

    sent = []

    class _Rec(_Http):
        async def post(self, url, json=None, headers=None):
            sent.append(json["signal"])
            return await self._next(url)
    http = _Rec(_Resp({"ok": True}))
    scope = _window("rate_last", "_send_rating", httpx=SimpleNamespace(AsyncClient=lambda **_kw: http),
                    NOTE_ERR="ERR")
    lit, rereads, said = [], [], []
    win = SimpleNamespace(_last_reply_rid="r1", _rated=None, _mood_note_shown=False, _note_activity=lambda: None,
                          _note=lambda text, tone=None: said.append(text),
                          _refresh_rating_chips=lambda: lit.append(win._rated),
                          refresh_mood=lambda: rereads.append(1))
    win._send_rating = lambda rid, signal, note: scope["_send_rating"](win, rid, signal, note)

    async def presses():
        for signal, note in (("positive", ""), ("positive", ""), ("negative", ""), ("negative", "wrong year"),
                             ("negative", "")):
            scope["rate_last"](win, signal, note)
            await _spin()
    asyncio.run(presses())
    assert sent == ["positive", "retract:positive", "negative", "negative", "retract:negative"]
    assert lit == ["positive", None, "negative", "negative", None] and len(rereads) == 5 and said == []

    fail = _Rec(_Resp({"error": "agent restarting"}, 400))
    scope = _window("_send_rating", httpx=SimpleNamespace(AsyncClient=lambda **_kw: fail), NOTE_ERR="ERR")
    win._rated = "positive"
    asyncio.run(scope["_send_rating"](win, "r1", "retract:positive", ""))
    assert win._rated == "positive" and said == ["thumb not taken back: agent restarting"]


def test_the_handheld_says_once_that_a_set_mood_holds_and_rereads_the_mood():
    """F15: the web page showed the agent's "your set mood holds" line; on the handheld the thumb was
    recorded and nothing was said."""
    http = _Http(_Resp({"ok": True, "mood_note": NOTE}))
    scope = _window("_send_rating", httpx=SimpleNamespace(AsyncClient=lambda **_kw: http), NOTE_ERR="ERR")
    said, rereads, chips = [], [], []
    win = SimpleNamespace(_last_reply_rid="r1", _rated=None, _mood_note_shown=False,
                          _note=lambda text, tone=None: said.append((text, tone)),
                          _refresh_rating_chips=lambda: chips.append(1), refresh_mood=lambda: rereads.append(1))
    asyncio.run(scope["_send_rating"](win, "r1", "positive", ""))
    asyncio.run(scope["_send_rating"](win, "r1", "negative", ""))
    assert said == [(NOTE, None)] and win._rated == "negative" and len(rereads) == 2 and len(chips) == 2

    # a failed rating says why, in the error tone, and does not re-read
    fail = _Http(_Resp({"error": "no trajectory found"}, 400))
    scope = _window("_send_rating", httpx=SimpleNamespace(AsyncClient=lambda **_kw: fail), NOTE_ERR="ERR")
    said.clear(), rereads.clear()
    asyncio.run(scope["_send_rating"](win, "r1", "positive", ""))
    assert said == [("rating not recorded: no trajectory found", "ERR")] and rereads == []


def test_the_handheld_window_starts_with_a_mood_watch_and_ends_a_turn_with_a_reread():
    """Wiring, walked on the AST: the mood state is set before the window's first status draw, the
    status line is drawn WITH the words, and a finished turn asks for the re-read."""
    import ast
    tree = _client_tree()
    methods = {n.name: n for cls in tree.body if isinstance(cls, ast.ClassDef) for n in cls.body
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    # set where the window is built (`initUI`, the method that makes the status line), before its first draw
    build = methods["initUI"]
    set_at = {t.attr: n.lineno for n in ast.walk(build) if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Attribute)}
    first_draw = min(c.lineno for c in ast.walk(build) if isinstance(c, ast.Call)
                     and ast.unparse(c.func) == "self.update_stats")
    for name in ("_mood_watch", "_mood_words", "_mood_refresh_due", "_mood_note_shown", "_mood_reading",
                 "_mood_again"):
        assert set_at[name] < first_draw, name
    drawn = [kw for c in ast.walk(methods["update_stats"]) if isinstance(c, ast.Call)
             and getattr(c.func, "attr", "") == "status_html" for kw in c.keywords if kw.arg == "mood"]
    assert len(drawn) == 1 and ast.unparse(drawn[0].value) == "self._mood_words"
    callers = sorted(name for name, fn in methods.items()
                     if any(isinstance(c, ast.Call) and ast.unparse(c.func) == "self.refresh_mood"
                            for c in ast.walk(fn)))
    assert len(callers) == 2 and "_send_rating" in callers     # the turn's end and the thumb


# ── /api/health ─────────────────────────────────────────────────────────────

KEYS = {"label", "intensity", "manner", "manner_intensity", "manner_until", "set_at", "source", "cause",
        "held_until", "rest", "face", "problem", "p", "e", "shade", "shade_at", "shade_age_s"}


def _health(context):
    from ghost_agent.api import routes
    return routes._health_mood(context)


def _real(tmp_path, rest=None):
    from ghost_agent.selfhood.model import SelfModel
    sm = SelfModel(root=tmp_path / "self")
    if rest is not None:
        sm.state.attach_rest(lambda: rest)
    return sm


def test_health_sends_the_manners_level_and_end_and_the_holds_end(tmp_path):
    """F10 on today's engine. Fails in the reviewed world: the block had the manner's name only."""
    from ghost_agent.selfhood import mood as M
    sm = _real(tmp_path)
    sm.state.set_manner("evil", 3)
    sm.state.set_owner_mood("irritable", M.ANCHOR_DIRECTION["irritable"], 2)
    now = sm.state.mood()
    got = _health(SimpleNamespace(self_model=sm))
    assert set(got) == KEYS
    assert (got["label"], got["intensity"], got["face"], got["source"]) == ("irritable", 2, "irritable", "owner")
    assert got["manner"] == "evil" and got["manner_intensity"] == now.manner_intensity and 1 <= got["manner_intensity"] <= 3
    assert got["manner_until"] == now.manner_steps[-1][0] and got["held_until"] == now.held_until != ""
    # both end at the day's end, 04:00 on this machine's clock — and that is what the clients print
    assert agentapi.mood_clock(got["manner_until"]) == agentapi.mood_clock(got["held_until"]) == "04:00"
    assert agentapi.mood_words(agentapi.mood_view(got)) == \
        f"irritable, 2 of 3 · manner evil, {got['manner_intensity']} of 3 — until 04:00"
    assert got["problem"] == ""


def test_health_sends_one_face_label_and_the_fallback_is_the_rest(tmp_path):
    """W1/W4 on today's engine (no ``stats()["face"]``): neutral with a resting point → the rest's region."""
    got = _health(SimpleNamespace(self_model=_real(tmp_path, rest=(0.12, -0.06))))
    assert (got["label"], got["intensity"], got["rest"], got["face"]) == ("neutral", 0, "calm", "calm")
    assert (got["manner"], got["manner_intensity"], got["manner_until"], got["held_until"]) == ("", 0, "", "")
    assert agentapi.mood_words(agentapi.mood_view(got)) == "rests calm"
    plain = _health(SimpleNamespace(self_model=_real(tmp_path / "z")))
    assert (plain["face"], plain["rest"]) == ("neutral", "neutral")


class _View(SimpleNamespace):
    pass


def _engine(*views, load_problem="", rest=(0.12, -0.06)):
    """A state thread whose mood is a different view at every read, and a self-model whose ``stats`` must
    never be asked (it rebuilds a search index: ~50 ms on the event loop)."""
    reads, left = [], list(views)

    def mood():
        reads.append(1)
        return left.pop(0) if len(left) > 1 else left[0]

    def stats(**_kw):
        raise AssertionError("health asked SelfModel.stats()")
    state = SimpleNamespace(mood=mood, load_problem=load_problem, rest=lambda: rest)
    return SimpleNamespace(self_model=SimpleNamespace(state=state, stats=stats)), reads


def _v(label, n, **kw):
    base = dict(label=label, intensity=n, manner="", manner_intensity=0, source="auto", set_at="", cause="",
                held_until="", manner_steps=())
    return _View(**{**base, **kw})


def test_health_builds_the_block_from_one_read_and_never_asks_stats():
    """R2-5. Fails with a second read: a thumb lands between them (`content, 1` was read, then the mood is
    `calm`) and the block says label content with face calm. And fails where health calls ``stats()``."""
    ctx, reads = _engine(_v("content", 1, cause="a thumbs-up", held_until="2026-11-12T02:00:00Z", source="owner"),
                         _v("calm", 2), _v("neutral", 0))
    got = _health(ctx)
    assert reads == [1]
    assert (got["label"], got["intensity"], got["face"], got["cause"], got["held_until"], got["source"]) == \
        ("content", 1, "content", "a thumbs-up", "2026-11-12T02:00:00Z", "owner")
    assert got["rest"] == "calm"
    # every block health can send is one both clients can show: 300 states, each read exactly once
    from ghost_agent.selfhood import mood as M
    rng = random.Random(7)
    for _ in range(300):
        label = rng.choice(list(M.LABELS) + ["neutral", "smug", "", 7, None])
        n = rng.choice([0, 0, 1, 2, 3, 9, -2, True, "2", None])
        rest = rng.choice([(0.0, 0.0), (0.12, -0.06), (-0.12, 0.0), (0.0, -0.12), ("x", 1), None, (float("nan"), 0)])
        view = _v(label, n, manner=rng.choice(["", "evil", 7]), manner_intensity=rng.choice([0, 2, 9, "1"]),
                  manner_steps=rng.choice([(), (("2026-11-12T02:00:00Z", 0),), "soon", ((1, 2),), None]),
                  held_until=rng.choice(["", "2026-11-12T02:00:00Z", 5]))
        ctx, reads = _engine(view, _v("irritable", 3), rest=rest)
        got = json.loads(json.dumps(_health(ctx)))
        assert reads == [1] and set(got) == KEYS, (label, n)
        assert got["face"] == M.face_label(got["label"], got["intensity"], rest), (label, n, rest, got)
        assert (got["intensity"] > 0) == (got["label"] != "neutral") and got["rest"] == M.rest_label(rest)
        assert agentapi.mood_view(got) is not None, got                  # never a block a client must drop


def test_the_face_rule_is_the_engines_and_health_keeps_no_copy():
    """W1: one rule, one implementation. ``routes`` has no rest/face rule of its own any more."""
    import ast
    import inspect
    from ghost_agent.api import routes
    from ghost_agent.selfhood import mood as M
    assert not hasattr(routes, "_rest_label")
    fn = next(n for n in ast.parse(inspect.getsource(routes)).body
              if isinstance(n, ast.FunctionDef) and n.name == "_health_mood")
    called = {ast.unparse(c.func) for c in ast.walk(fn) if isinstance(c, ast.Call)}
    assert {"_M.face_label", "_M.rest_label"} <= called and "_M.region" not in called
    # and the block follows that rule where it differs from a naive one: an unhurried rest is calm, not bored
    got = _health(_engine(_v("neutral", 0), rest=(0.0, -0.12))[0])
    assert (got["face"], got["rest"]) == (M.rest_label((0.0, -0.12)), "calm") == ("calm", "calm")


def test_the_manners_end_comes_from_the_views_last_step():
    got = _health(_engine(_v("neutral", 0, manner="evil", manner_intensity=2,
                             manner_steps=(("2026-11-12T00:00:00Z", 1), ("2026-11-12T02:00:00Z", 0))))[0])
    assert (got["manner"], got["manner_intensity"], got["manner_until"]) == ("evil", 2, "2026-11-12T02:00:00Z")
    assert got["held_until"] == ""
    got = _health(_engine(_v("neutral", 0, held_until="2026-11-12T03:00:00Z"))[0])
    assert got["held_until"] == ""                      # a neutral mood is not held


@pytest.mark.parametrize("load_problem,want", [
    ("unreadable: JSONDecodeError: Expecting value", "unreadable: JSONDecodeError: Expecting value"),
    ("  truncated file  ", "truncated file"),
    ("p" * 400, "p" * 120), ("", ""), (None, ""), (7, ""), (lambda: "x", ""),
])
def test_health_says_when_the_state_file_could_not_be_read(load_problem, want):
    """F12. Fails where an unreadable state reads as a healthy neutral: both clients then say so in words."""
    got = _health(_engine(_v("neutral", 0), load_problem=load_problem, rest=(0.0, 0.0))[0])
    assert got["problem"] == want
    words = agentapi.mood_words(agentapi.mood_view(got))
    assert (words == "mood unreadable") is bool(want)
    # R2-4: beside a real mood it is added, and the look stays the mood's
    got = _health(_engine(_v("cheerful", 2), load_problem=load_problem)[0])
    assert agentapi.mood_words(agentapi.mood_view(got)) == \
        "cheerful, 2 of 3" + (" · state file was unreadable at start" if want else "")


def test_the_real_state_thread_says_an_unreadable_file_through_health(tmp_path):
    """End to end on the engine's own ``load_problem``: a truncated state.json."""
    from ghost_agent.selfhood.model import SelfModel
    sm = SelfModel(root=tmp_path / "self")
    sm.state.set_manner("terse", 2)
    sm.state.path.write_text(sm.state.path.read_text(encoding="utf-8")[:40], encoding="utf-8")
    got = _health(SimpleNamespace(self_model=SelfModel(root=tmp_path / "self")))
    assert got["problem"].startswith("unreadable: ") and (got["label"], got["manner"]) == ("neutral", "")
    assert agentapi.mood_words(agentapi.mood_view(got)) == "mood unreadable"


def test_health_without_a_self_model_or_with_a_mock_is_the_neutral_block():
    from ghost_agent.api import routes
    for ctx in (None, SimpleNamespace(), SimpleNamespace(self_model=None), MagicMock(),
                SimpleNamespace(self_model=SimpleNamespace(state=SimpleNamespace(
                    mood=lambda: (_ for _ in ()).throw(RuntimeError("boom")), load_problem="unreadable")))):
        got = _health(ctx)
        assert set(got) == KEYS and (got["label"], got["intensity"], got["face"]) == ("neutral", 0, "neutral")
    assert got["problem"] == "unreadable"                # kept even when the mood read itself failed
    assert _health(None) is not routes._MOOD_NEUTRAL and _health(None) == routes._MOOD_NEUTRAL


def test_the_health_endpoint_serves_that_block(tmp_path):
    from ghost_agent.api import routes
    sm = _real(tmp_path, rest=(0.12, -0.06))
    sm.state.set_manner("terse", 2)
    agent = SimpleNamespace(context=SimpleNamespace(self_model=sm, llm_client=None, scheduler=None,
                                                     memory_system=None))
    req = MagicMock()
    req.app = SimpleNamespace(state=SimpleNamespace(agent=agent, biological_task=None, boot_monotonic=None,
                                                    resolved_config={}))
    body = json.loads(asyncio.new_event_loop().run_until_complete(routes.api_health(req)).body)
    assert body["mood"] == routes._health_mood(agent.context)
    assert (body["mood"]["face"], body["mood"]["manner"], body["mood"]["manner_intensity"] >= 1) == ("calm", "terse", True)


# ── 2026-11-12: no mood words under the input ───────────────────────────────


@pytest.fixture(autouse=True)
def _two_hour_half_life(monkeypatch):
    """§4US: these tests count time in units of the 2 h half-life they were written for (0.8 after 2 h is
    0.4); they test the decay's mechanics, not its length. The live value (4 h) is pinned in
    tests/test_4us_mood_visible.py."""
    from ghost_agent.selfhood import mood as _M
    monkeypatch.setattr(_M, "HALF_LIFE_S", 7200.0)


def test_the_handheld_knows_every_mood_of_the_engine():
    from ghost_agent.selfhood import mood
    assert set(agentapi.MOOD_LABELS) == set(mood.LABELS) | {"neutral"}

