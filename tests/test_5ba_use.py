"""§5BA: faults an owner met while using the agent.

One conversation could not be deleted and the erase of everything was used for it; a batch of pictures lost its last ones
and was told the node is offline; a file over 100 MB was refused; a long calculation was killed for being quiet.
Each test names the world it fails in. Invented data."""
import asyncio
import importlib.util
import io
import json
import os
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _5ao_app import MEMBER, OWNER, PROBE, make_app  # noqa: E402

from ghost_agent.api import body_limit as BL
from ghost_agent.core import erase_all as EA
from ghost_agent.core import erased_copies as EC
from ghost_agent.core import llm as L
from ghost_agent.core.llm import LLMClient, NodeSaturated
from ghost_agent.core.sessions import SessionStore
from ghost_agent.core.turns import TurnRegistry
from ghost_agent.memory.projects import ProjectStore
from ghost_agent.sandbox import jobs as J
from ghost_agent.tools import memory as M
from ghost_agent.tools import vision as V
from ghost_agent.tools.registry import TOOL_DEFINITIONS
from ghost_agent.utils import provenance
from ghost_agent.utils.logging import conversation_key_context, request_id_context, requester_role_context

ROOT = Path(__file__).resolve().parents[1]
U = lambda t: {"role": "user", "content": t}            # noqa: E731
A = lambda t: {"role": "assistant", "content": t}       # noqa: E731


@pytest.fixture(autouse=True)
def _module_state(monkeypatch):
    for name in ("_serving", "_restarting"):
        monkeypatch.setattr(EA, name, False)
    monkeypatch.setattr(EA, "_discard_container", lambda box: None)      # never a real container from a test


@pytest.fixture
def say(monkeypatch):
    """The owner's turn, in this conversation, with this message."""
    toks = []

    def _say(message="", rid="req-the-owner", sid="mine"):
        toks.append((request_id_context, request_id_context.set(rid)))
        toks.append((conversation_key_context, conversation_key_context.set(f"session:{sid}" if sid else "")))
        monkeypatch.setattr(provenance, "user_message", lambda req_id=None: message)
    yield _say
    for var, t in reversed(toks):
        var.reset(t)


# ── 1a. one conversation ─────────────────────────────────────────────────

@pytest.fixture
def world(tmp_path):
    home = tmp_path / "home"
    store = SessionStore(home / "system" / "sessions")
    for sid, first in (("mine", "Plan the trip to Kos"), ("boat", "Sell the boat"), ("boat2", "Paint the boat"), ("tax", "Tax form")):
        store.append_turn(sid, [U(first)], "Fine.")
    ctx = SimpleNamespace(memory_dir=home / "system" / "memory", session_store=store, project_store=None, scratchpad=None,
                          llm_client=None, sandbox_manager=None)
    reg = TurnRegistry()
    return SimpleNamespace(agent=SimpleNamespace(context=ctx, turn_registry=reg), store=store, turns=reg, home=home)


def _kb(w, action, **kw):
    async def go():
        out = await M.tool_knowledge_base(action=action, owner_agent=w.agent, **kw)
        await asyncio.sleep(0.25)                       # what follows the end of the turn
        return out
    return asyncio.run(go())


def test_this_conversation_goes_and_the_others_stay(world, say):
    """Fails where the only delete is the one of everything, or a facts store is touched on the way."""
    say("delete this conversation")
    out = _kb(world, "delete_conversation", conversation="this")
    assert world.store.get("mine") is None and world.store.get("boat") and world.store.get("tax")
    assert "DELETED: this conversation" in out and "facts" in out and "forget" in out
    assert not (world.home / "system" / EA.REQUEST_NAME).exists()


def test_the_turn_that_asked_is_not_written_down_again(world, say):
    """Fails where the end of the asking turn stores the conversation it has just deleted."""
    say("delete this conversation")
    began = time.monotonic()
    _kb(world, "delete_conversation", conversation="this")
    world.store.append_turn("mine", [U("Plan the trip to Kos"), A("Fine."), U("delete this conversation")], "Done.", started_at=began)
    assert world.store.get("mine") is None


def test_the_notes_the_asking_turn_leaves_at_its_end_go_too(world, say):
    """Fails where the work of the deleted conversation, saved when the turn ends, is told to the next message."""
    from ghost_agent.core import step_memory as SM
    say("delete this conversation", rid="r-asks")

    async def go():
        turn = world.turns.register("r-asks", session_id="mine", kind="owner")
        await M.tool_knowledge_base(action="delete_conversation", conversation="this", owner_agent=world.agent)
        SM.store_last_work("mine", "ran ls")
        await asyncio.sleep(0.25)
        assert SM.recall_last_work("mine"), "the turn is still running"
        world.turns.unregister("r-asks", turn)
        await asyncio.sleep(0.3)
    try:
        asyncio.run(go())
        assert not SM.recall_last_work("mine")
    finally:
        SM.forget_last_work("mine")


@pytest.mark.parametrize("name", ["tax", "Tax form", "tax FO", "session:tax"])
def test_a_named_conversation_goes(world, say, name):
    """Fails where it can only be named by an id the owner never sees."""
    say("delete the tax one")
    assert "DELETED: the conversation 'Tax form'" in _kb(world, "delete_conversation", conversation=name)
    assert world.store.get("tax") is None and world.store.get("mine")


@pytest.mark.parametrize("name,code", [("boat", None), ("the boat", "conversation_several"), ("harbour", "conversation_not_found")])
def test_several_or_none_deletes_nothing_and_lists(world, say, name, code):
    """Fails where the first of two matches goes. An exact id is not ambiguous."""
    say("delete the boat one")
    out = _kb(world, "delete_conversation", conversation=name)
    if code is None:
        assert world.store.get("boat") is None and world.store.get("boat2")
    else:
        assert out.reason_code == code and "boat2" in out and len(world.store.list(50)) == 4


@pytest.mark.parametrize("name", ["", None, "list"])
def test_without_a_name_it_lists_and_deletes_nothing(world, say, name):
    """Fails where a call without a name takes the running conversation."""
    say("which conversations do you have?")
    out = _kb(world, "delete_conversation", conversation=name)
    assert all(s in out for s in ("mine", "boat2", "THIS conversation")) and len(world.store.list(50)) == 4


@pytest.mark.parametrize("who", ["member", "probe", "background"])
@pytest.mark.parametrize("action", ["delete_conversation", "undo_erase_all", "delete_erased_copy"])
def test_only_the_owners_turn(world, say, who, action):
    """Fails where a member, a test turn or a scheduled run deletes the owner's conversation or decides on an erase."""
    say("delete it", rid={"probe": "probe-1", "background": "sched-1"}.get(who, "req-1"))
    tok = requester_role_context.set("member" if who == "member" else "")
    try:
        out = _kb(world, action, conversation="tax", quote="delete it")
    finally:
        requester_role_context.reset(tok)
    assert world.store.get("tax") and getattr(out, "status", "") != "ok" and "DELETED" not in out


def test_a_conversation_with_a_running_request_is_left(world, say):
    say("delete the tax one")
    world.turns.register("r2", session_id="tax", kind="owner")
    assert _kb(world, "delete_conversation", conversation="tax").reason_code == "conversation_busy" and world.store.get("tax")


def test_a_page_that_still_shows_it_does_not_bring_it_back():
    """Fails where the next message from an open page, which sends all it shows, stores the deleted conversation again."""
    app, agent = make_app()
    c, store = TestClient(app), agent.context.session_store
    shown = [U("the code of the shed is 4711"), A("noted")]
    c.post("/api/chat", json={"session_id": "s1", "messages": shown[:1]}, headers=OWNER)
    assert c.delete("/api/sessions/s1", headers=OWNER).status_code == 200
    for again in range(2):                              # the second time after the process has started again
        c.post("/api/chat", json={"session_id": "s1", "messages": shown + [U("and the weather?")]}, headers=OWNER)
        said = json.dumps(store.get("s1").to_dict())
        assert "weather" in said and "4711" not in said, again
        assert "4711" not in json.dumps(agent.seen[-1], default=str)
        store._buried = None
    assert "4711" not in (store.root / "deleted.jsonl").read_text()


def test_a_page_that_is_some_requests_behind_does_not_bring_it_back():
    """Fails where a second page, open since before the last requests, stores the older messages again; or where the
    same question, asked anew after the delete, is dropped with its new reply."""
    app, agent = make_app()
    c, store = TestClient(app), agent.context.session_store
    old = [U("the code of the shed is 4711"), A("the reply"), U("and the boat?"), A("the reply")]
    for n in (1, 3):
        c.post("/api/chat", json={"session_id": "s1", "messages": old[:n]}, headers=OWNER)
    c.post("/api/chat", json={"session_id": "s1", "messages": old + [U("ok then")]}, headers=OWNER)
    c.delete("/api/sessions/s1", headers=OWNER)
    for behind in (2, 4):
        store._buried = None                            # the process has started again
        c.post("/api/chat", json={"session_id": "s1", "messages": old[:behind] + [U("another")]}, headers=OWNER)
        assert [m["content"] for m in store.get("s1").messages if m["role"] == "user"][0] == "another", behind
        assert "4711" not in json.dumps(store.get("s1").to_dict())
    fresh = [old[0], A("a new reply"), U("another")]
    assert store.without_deleted("s1", fresh) == fresh
    assert "4711" not in (store.root / "deleted.jsonl").read_text()


def test_the_same_words_as_the_newest_request_are_not_dropped():
    """Fails where a new request with the words of a deleted one is taken for the deleted one."""
    app, agent = make_app()
    c, store = TestClient(app), agent.context.session_store
    c.post("/api/chat", json={"session_id": "s1", "messages": [U("hello")]}, headers=OWNER)
    c.delete("/api/sessions/s1", headers=OWNER)
    assert c.post("/api/chat", json={"session_id": "s1", "messages": [U("hello")]}, headers=OWNER).status_code == 200
    assert store.get("s1").messages[0]["content"] == "hello"


def test_the_two_actions_point_at_each_other():
    """Fails where the model finds only the erase of everything when one conversation is meant."""
    kb = next(t["function"] for t in TOOL_DEFINITIONS if t["function"]["name"] == "knowledge_base")
    assert {"delete_conversation", "undo_erase_all", "delete_erased_copy"} <= set(kb["parameters"]["properties"]["action"]["enum"])
    said = json.dumps(kb)
    assert {"conversation", "for_good", "which", "quote"} <= set(kb["parameters"]["properties"])
    assert said.count("delete_conversation") >= 3


# ── 1b. an erase can be undone ───────────────────────────────────────────

SECRET = "Elena said the word pomegranate"


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "home"
    for rel in ("system/trajectories/2026-12-24/s.jsonl", "system/selfhood/diary.jsonl", "system/backups/2026-a/profile.json",
                "system/memory/chroma.sqlite3", "system/memory/7d6a/data.bin", "system/memory/user_profile.json",
                "system/scheduled_tasks.json", "quarantine/q/f.bin", "sandbox/acquired_skills/r.json"):
        (h / rel).parent.mkdir(parents=True, exist_ok=True)
        (h / rel).write_text(SECRET + "\n")
    (h / "system/ghost-agent.log").write_text(SECRET + "\n")
    SessionStore(h / "system/sessions").append_turn("s1", [U(SECRET)], "Noted.")
    store = ProjectStore(h / "system/memory", sandbox_root=h / "sandbox")
    pid = store.create_project(title="Harbour survey", kind="GENERAL", goal="charts")
    store.add_change(pid, ask=SECRET, added=["a.txt"], summary="added a.txt")
    (h / "sandbox/projects" / pid).mkdir(parents=True, exist_ok=True)
    (h / "sandbox/projects" / pid / "a.txt").write_text("chart")
    return SimpleNamespace(path=h, pid=pid)


def _tree(h: Path) -> dict:
    skip = ("erased_copies/", f"system/{EA.REPORT_NAME}", "system/memory/projects.db", "system/memory/store.writer.lock")
    return {r: p.read_bytes() for p in h.rglob("*") if p.is_file() and not p.is_symlink()
            for r in [p.relative_to(h).as_posix()] if not r.startswith(skip)}


def _erase(h: Path, files=False, for_good=False):
    EA.request(h, files, for_good)
    return EA.run_if_requested(h)


def _undo(h: Path, cid=None):
    EC.request_restore(h, cid or EC.copies(h)[0]["id"])
    return EA.run_if_requested(h)


def _asks(h, pid):
    c = sqlite3.connect(h / "system/memory/projects.db")
    try:
        return [r[0] for r in c.execute("SELECT ask FROM project_changes WHERE project_id = ?", (pid,))]
    finally:
        c.close()


@pytest.mark.parametrize("files", [False, True])
def test_an_erase_is_out_of_use_and_the_undo_brings_all_of_it_back(home, files):
    """Fails where the erase deletes at once, leaves the words where something reads them, or the undo loses a file."""
    h, before = home.path, _tree(home.path)
    rep = _erase(h, files)
    left = _tree(h)
    assert not [r for r, b in left.items() if b"pomegranate" in b] and (files or SECRET not in _asks(h, home.pid))
    assert (h / "sandbox/projects" / home.pid / "a.txt").exists() is not files
    assert os.stat(h / EC.FOLDER).st_mode & 0o777 == 0o700
    assert "undo the erase" in EA.summary(rep) and time.strftime("%Y-%m-%d", time.localtime(time.time() + EC.KEEP_S)) in EA.summary(rep)
    rep = _undo(h)
    assert rep["ok"] and rep["failed"] == [], rep
    after = _tree(h)
    assert {r: b for r, b in before.items() if after.get(r) != b and "PROJECT_CHANGELOG" not in r} == {}
    assert SECRET in _asks(h, home.pid)
    assert SessionStore(h / "system/sessions").get("s1").messages[0]["content"] == SECRET
    assert EC.copies(h) == [] and "undone" in EA.summary(rep)


def test_a_page_that_sent_the_old_conversation_again_does_not_double_it(home):
    """Fails where the undo joins a conversation with the copy an open page has stored since the erase."""
    h = home.path
    _erase(h)
    SessionStore(h / "system/sessions").append_turn("s1", [U(SECRET), A("Noted."), U("and now?")], "Now this.")
    _undo(h)
    assert [m["content"] for m in SessionStore(h / "system/sessions").get("s1").messages] == [SECRET, "Noted.", "and now?", "Now this."]


def test_what_came_after_the_erase_is_not_lost(home):
    """Fails where the undo writes over a new conversation, a new row, or the memory made since."""
    h = home.path
    _erase(h)
    s = SessionStore(h / "system/sessions")
    s.append_turn("s1", [U("a new start")], "Yes.")
    s.append_turn("s2", [U("Markos called")], "Noted.")
    (h / "system/selfhood").mkdir(exist_ok=True)
    (h / "system/selfhood/diary.jsonl").write_text("a new day\n")
    (h / "system/memory/user_profile.json").write_text("new profile")
    rep = _undo(h)
    s = SessionStore(h / "system/sessions")
    assert [m["content"] for m in s.get("s1").messages] == [SECRET, "Noted.", "a new start", "Yes."]
    assert s.get("s2")
    assert (h / "system/selfhood/diary.jsonl").read_text() == SECRET + "\na new day\n"
    assert (h / "system/memory/user_profile.json").read_text() == SECRET + "\n"
    since, = EC.copies(h)
    assert since["kind"] == "since" and since["expires"] is None and since["id"] in EA.summary(rep)
    assert _undo(h, since["id"])["ok"]                    # the newer one can be put in use instead
    assert (h / "system/memory/user_profile.json").read_text() == "new profile"


@pytest.mark.parametrize("step", ["set_aside", "put_back", "join", "projects"])
@pytest.mark.parametrize("when", ["before", 1, 2, 4, 6, 8, 10])
def test_a_crash_in_the_undo_goes_on_at_the_next_start(home, monkeypatch, step, when):
    """Fails where a second start takes the half restored old data for new data, or gives up on the rest."""
    h, before = home.path, _tree(home.path)
    _erase(h)
    (h / "system/memory/user_profile.json").write_text("new profile")
    (h / "system/memory/new_index.bin").write_text("new index")
    real, move, n = getattr(EC._Restore, step), EC.move, []
    with monkeypatch.context() as m:
        def dies(self, *a):
            if when == "before":
                raise KeyboardInterrupt

            def nth(src, dst, lift=True, across=True):
                n.append(src)
                if len(n) == when:
                    raise KeyboardInterrupt
                return move(src, dst, lift, across)
            m.setattr(EC, "move", nth)
            real(self, *a)
            raise KeyboardInterrupt
        m.setattr(EC._Restore, step, dies)
        with pytest.raises(KeyboardInterrupt):
            _undo(h)
    rep = EA.run_if_requested(h)
    assert rep["ok"] and rep["failed"] == []
    after = _tree(h)
    assert {r for r, b in before.items() if after.get(r) != b and "PROJECT_CHANGELOG" not in r} == set()
    assert SECRET in _asks(h, home.pid)
    kept = [p for p in (h / EC.FOLDER).rglob("user_profile.json")]
    assert [p.read_text() for p in kept] == ["new profile"]
    assert not (h / "system/memory/new_index.bin").exists(), "a file of the newer memory was mixed into the old one"


def test_a_crash_in_the_erase_goes_on_in_the_same_copy(home, monkeypatch):
    """Fails where the second start makes a second copy, and an undo brings back a half."""
    h, before, real, n = home.path, _tree(home.path), EC.move, []

    def dies(src, dst, lift=True, across=True):
        n.append(src)
        if len(n) == 4:
            raise KeyboardInterrupt
        return real(src, dst, lift, across)
    with monkeypatch.context() as m:
        m.setattr(EC, "move", dies)
        with pytest.raises(KeyboardInterrupt):
            _erase(h)
    taken = [p.relative_to(h) for p in n[:3]]
    for rel in taken:
        (h / rel).parent.mkdir(parents=True, exist_ok=True)
        (h / rel).write_text("made by the start in between")
    EA.run_if_requested(h)
    assert len(EC.copies(h)) == 1 and b"pomegranate" not in b"".join(_tree(h).values())
    made = [p for p in (h / EC.FOLDER).rglob("*") if p.is_file() and b"in between" in p.read_bytes()]
    assert len(made) == 3                                 # kept under names of their own, not written over, not dropped
    _undo(h)
    after = _tree(h)
    assert {r for r, b in before.items() if after.get(r) != b and "PROJECT_CHANGELOG" not in r} == set()


def test_a_copy_goes_after_seven_days_also_when_the_agent_was_down(home):
    """Fails where the end depends on a timer that a stopped agent does not run, or a copy goes early."""
    h = home.path
    _erase(h)
    assert EC.purge(h, time.time() + EC.KEEP_S - 60) == [] and len(EC.copies(h)) == 1
    late = time.time() + 30 * 86400
    assert EC.copies(h, late) == []                       # not offered any more, even before it is deleted
    os.chmod(next(p for p in (h / EC.FOLDER).rglob("*") if p.is_dir() and p.name == "7d6a"), 0o500)
    assert EC.purge(h, late) == [] and not list((h / EC.FOLDER).iterdir())


def _hours(h, monkeypatch, steps, wall=None, before=None):
    """The hourly loop with a clock of its own: each step is (real seconds that pass, seconds the clock is set by).
    Returns, at each wait, how many copies lie there and the days the newest has left."""
    wall, ticks, seen, started = [wall or time.time()], [100.0], [], []
    monkeypatch.setattr(EC.time, "time", lambda: wall[0])
    monkeypatch.setattr(EC, "_ticks", lambda: ticks[0])

    async def hour(_s):
        lie = [p.name for p in (h / EC.FOLDER).iterdir()]
        have = EC.copies(h, now=0)
        seen.append((len(lie), round((have[0]["expires"] - wall[0]) / 86400, 1) if have else None))
        if len(seen) > len(steps):
            raise asyncio.CancelledError
        real, clock = steps[len(seen) - 1]
        ticks[0] += real
        wall[0] += real + clock
    monkeypatch.setattr(EC.asyncio, "sleep", hour)
    from ghost_agent.utils import logging as LG
    monkeypatch.setattr(LG, "spawn_bg", lambda coro, **k: started.append(coro))
    assert EC.start_purging(SimpleNamespace(memory_dir=h / "system/memory", activity_log=None))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(started[0])
    return seen


def test_what_is_over_goes_after_an_hour_never_at_the_start(home, monkeypatch):
    """Fails where nothing calls the purge, or where the start itself deletes: its clock may still be wrong."""
    h = home.path
    _erase(h)
    seen = _hours(h, monkeypatch, [(3600, 0)], wall=time.time() + 8 * 86400)
    assert [n for n, _ in seen] == [1, 0]


def test_a_wrong_clock_at_the_start_costs_nothing(home, monkeypatch):
    """Fails where a computer that starts 30 days ahead and corrects itself deletes the copy, or shortens its days."""
    h = home.path
    _erase(h)
    seen = _hours(h, monkeypatch, [(3600, -30 * 86400), (3600, 0)], wall=time.time() + 31 * 86400)
    assert seen == [(1, -24.0), (1, 6.0), (1, 5.9)]


def test_a_clock_that_was_behind_at_the_start_does_not_make_it_longer(home, monkeypatch):
    """Fails where a start in the year 2001 followed by the right time keeps the copy for a quarter of a century."""
    h = home.path
    _erase(h)
    seen = _hours(h, monkeypatch, [(3600, 9000 * 86400), (7 * 86400, 0)], wall=time.time() - 9000 * 86400)
    assert [n for n, _ in seen] == [1, 1, 0] and seen[1][1] == 7.0


DAMAGED = ['{torn', None, '{"expires": "soon", "at": 1}', '{"kind": "erase", "at": 1, "expires": []}', '{"kind": "erase", "at": NaN, "expires": 1}',
           '{"kind": "erase"}', '{"kind": "since", "at": "x", "expires": null}', '{"kind": "erase", "at": 1782000000, "expires": 1782000001}',
           '{"kind": "erase", "at": 1e300, "expires": 1e301}']


@pytest.mark.parametrize("text", DAMAGED)
def test_a_copy_with_a_damaged_record_stays_and_is_said(home, text):
    """Fails where a damaged date ends every start or deletes the copy, or where it is kept for ever and nobody told."""
    h, said = home.path, []
    _erase(h)
    cid = EC.copies(h)[0]["id"]
    m = h / EC.FOLDER / cid / EC.MANIFEST
    m.unlink() if text is None else m.write_text(text)
    assert EC.purge(h, time.time() + 400 * 86400) == [] and [m["id"] for m in EC.copies(h)] == [cid]
    log = SimpleNamespace(record=lambda phase, t, **kw: said.append(t) or True)
    EC._tell_damaged(h, log)
    EC._tell_damaged(h, log)
    assert len(said) == 1 and cid in said[0] and "damaged" in EC.describe(EC.copies(h)[0])
    assert EC.choose(h) == (None, EC.copies(h)) and EC.choose(h, cid)[0]["id"] == cid       # only by its id
    (h / "system/new.jsonl").write_text("since")
    assert _erase(h)["ok"] and all(m.get("expires") for m in EC.copies(h)) and len(EC.copies(h)) == 2


def test_a_second_erase_keeps_both_copies_apart(home):
    """Fails where the second erase writes into the first copy or throws it away; each has its own undo."""
    h = home.path
    _erase(h)
    first = EC.copies(h)[0]["id"]
    SessionStore(h / "system/sessions").append_turn("s2", [U("Markos called")], "Noted.")
    _erase(h)
    second = EC.copies(h)[0]["id"]
    assert second != first and len(EC.copies(h)) == 2 and not list((h / "system/sessions").glob("s*.json"))
    _undo(h, first)
    s = SessionStore(h / "system/sessions")
    assert s.get("s1") and s.get("s2") is None and [m["id"] for m in EC.copies(h)] == [second]


def test_for_good_deletes_this_and_every_earlier_copy(home):
    """Fails where "for good" leaves the copy of last week."""
    h = home.path
    _erase(h)
    (h / "system/new.jsonl").write_text(SECRET)
    rep = _erase(h, for_good=True)
    assert not any(b"pomegranate" in p.read_bytes() for p in h.rglob("*") if p.is_file()) and EC.copies(h) == []
    assert "cannot be undone" in EA.summary(rep)


def test_a_copy_that_fails_half_way_leaves_nothing_but_the_original(tmp_path, monkeypatch):
    """Fails where the half copy stays and takes the room a second try needs, or where the original suffers."""
    (tmp_path / "a/d").mkdir(parents=True)
    (tmp_path / "a/d/1").write_text("x")
    (tmp_path / "a/d/2").write_text("no")
    os.chmod(tmp_path / "a/d/2", 0)
    real = os.rename
    monkeypatch.setattr(os, "rename", lambda a, b, **k: real(a, b, **k) if ".partial" in str(a)
                        else (_ for _ in ()).throw(OSError(18, "Cross-device link")))
    with pytest.raises(OSError):
        EC.move(tmp_path / "a/d", tmp_path / "b/d")
    assert list((tmp_path / "b").iterdir()) == [] and sorted(p.name for p in (tmp_path / "a/d").iterdir()) == ["1", "2"]


def _full(monkeypatch, *names, also_rename=False):
    """A move into the copy fails for ``names``; ``also_rename``: out of use is not possible either."""
    real = EC.move

    def refuses(src, dst, lift=True, across=True):
        if src.name in names and (EC.FOLDER in str(dst) or (also_rename and EC.PARKED in str(dst))):
            raise OSError(28, "No space left on device")
        return real(src, dst, lift, across)
    monkeypatch.setattr(EC, "move", refuses)


PROFILE = "system/memory/user_profile.json"


def test_what_cannot_be_moved_is_out_of_use_said_and_moved_later(home, monkeypatch):
    """Fails where a file the copy cannot take is deleted for good, stays in use, or the owner reads "erased" over it."""
    h = home.path
    with monkeypatch.context() as m:
        _full(m, "user_profile.json")
        rep = _erase(h)
        assert not (h / PROFILE).exists() and rep["not_yet"] == [PROFILE] and rep["in_use"] == []
        text = EA.summary(rep)
        assert text.startswith("Not everything") and f"NOT ERASED YET (1): {PROFILE}" in text and "still on the disk" in text
        hold, = [p for p, _base in EC.parked(h)]
        assert (hold / "user_profile.json").read_text() == SECRET + "\n" and os.stat(hold).st_mode & 0o777 == 0o700
        (h / PROFILE).write_text("made since")
        assert EA.run_if_requested(h) is None and EC.parked(h)                     # still no room: nothing changes
    rep = EA.run_if_requested(h)
    assert rep["settled"] == [PROFILE] and PROFILE in EA.summary(rep) and EC.parked(h) == []
    assert (h / PROFILE).read_text() == "made since"
    assert _undo(h)["ok"] and (h / PROFILE).read_text() == SECRET + "\n"


def test_an_undo_brings_back_what_never_got_into_the_copy(home, monkeypatch):
    """Fails where the undo looks only into the copy: the profile that waited beside it stayed out of use."""
    h = home.path
    with monkeypatch.context() as m:
        _full(m, "user_profile.json")
        _erase(h)
        rep = _undo(h)
    assert rep["ok"] and rep["failed"] == [] and (h / PROFILE).read_text() == SECRET + "\n" and EC.parked(h) == []


@pytest.mark.parametrize("changed", [False, True])
def test_what_stays_in_use_is_said_and_tried_again(home, monkeypatch, changed):
    """Fails where the owner is not told that a part is still in use, or the next start takes what was made since."""
    h = home.path
    with monkeypatch.context() as m:
        _full(m, "user_profile.json", also_rename=True)
        rep = _erase(h)
        assert rep["in_use"] == [PROFILE] and (h / PROFILE).read_text() == SECRET + "\n"
        assert f"STILL IN USE (1): {PROFILE}" in EA.summary(rep) and "next start" in EA.summary(rep)
        if not changed:
            assert EA.run_if_requested(h)["in_use"] == [PROFILE]
    if changed:
        time.sleep(0.02)
        (h / PROFILE).write_text("made since")
    rep = EA.run_if_requested(h)
    assert rep["in_use"] == [] and (h / PROFILE).exists() is changed
    assert not changed or "changed since the erase" in EA.summary(rep)
    assert EA.run_if_requested(h) is None
    _undo(h)
    assert (h / PROFILE).read_text() == ("made since" if changed else SECRET + "\n")


def test_the_workspace_on_another_disk_without_docker_loses_nothing(home, monkeypatch, tmp_path):
    """Fails where the erase deletes the whole workspace for good because it could not be copied: another disk is only
    copied with the container gone, and Docker could not be reached."""
    h, real = home.path, os.rename
    far = tmp_path / "far"
    (h / "sandbox").rename(far)
    os.symlink(far, h / "sandbox")

    def rename(a, b, **kw):
        if str(h / EC.FOLDER) in str(b) and ".partial" not in str(a) and ("sandbox" in str(a) or str(far) in str(a)):
            raise OSError(18, "Cross-device link")
        return real(a, b, **kw)
    monkeypatch.setattr(os, "rename", rename)
    before = {p.relative_to(far).as_posix(): p.read_bytes() for p in far.rglob("*") if p.is_file()}
    with monkeypatch.context() as m:
        m.setattr(EA, "_discard_container", lambda box: (_ for _ in ()).throw(OSError("no Docker")))
        rep = _erase(h, True)
        assert set(rep["not_yet"]) >= {"sandbox/projects"} and [p.name for p in far.iterdir()] == [EC.PARKED + rep["copy"]]
        assert EA.run_if_requested(h) is not None or EC.parked(h)
    monkeypatch.setattr(EA, "_discard_container", lambda box: None)
    rep = EA.run_if_requested(h)
    assert "sandbox/projects" in rep["settled"] and list(far.iterdir()) == []
    assert not (h / "system/restore_request.json").exists()
    assert _undo(h)["ok"]
    after = {p.relative_to(far).as_posix(): p.read_bytes() for p in far.rglob("*") if p.is_file()}
    assert {r for r, b in before.items() if after.get(r) != b and "PROJECT_CHANGE" not in r} == set()


def test_the_container_is_thrown_away_only_for_a_try_with_a_reason(home, monkeypatch, tmp_path):
    """Fails where one unreadable file in the workspace costs the sandbox container at every start."""
    h, real, thrown = home.path, os.rename, []

    def rename(a, b, **kw):
        if str(h / EC.FOLDER) in str(b) and ".partial" not in str(a) and "sandbox" in str(a):
            raise OSError(18, "Cross-device link")
        return real(a, b, **kw)
    monkeypatch.setattr(os, "rename", rename)
    monkeypatch.setattr(EA, "_discard_container", lambda box: thrown.append(1))
    locked = h / "sandbox/projects/locked.bin"
    locked.write_text("z")
    os.chmod(locked, 0)
    rep = _erase(h, True)
    assert rep["not_yet"] == ["sandbox/projects"] and len(thrown) == 1
    for tries in (2, 2, 2):                                    # the first start tries; then nothing is different
        assert EA.run_if_requested(h) is None and len(thrown) == tries
    room = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=9, used=9, free=0))
    assert EA.run_if_requested(h) is None and len(thrown) == 3  # another reason: tried once more
    assert EA.run_if_requested(h) is None and len(thrown) == 3
    monkeypatch.setattr(shutil, "disk_usage", room)
    assert EA.run_if_requested(h) is None and len(thrown) == 4 and EC.purge(h) == [] and len(EC.parked(h)) == 1
    hold, = [p for p, _b in EC.parked(h)]
    os.chmod(hold / "projects/locked.bin", 0o600)
    assert EA.run_if_requested(h)["settled"] == ["sandbox/projects"] and len(thrown) == 5 and EC.parked(h) == []


def test_a_part_whose_copy_has_ended_goes_with_the_purge_not_at_a_start(home, monkeypatch):
    """Fails where the start deletes what waits beside a copy that is gone, or where nothing ever does."""
    h = home.path
    with monkeypatch.context() as m:
        _full(m, "user_profile.json")
        rep = _erase(h)
    shutil.rmtree(h / EC.FOLDER / rep["copy"])
    assert EA.run_if_requested(h) is None and len(EC.parked(h)) == 1
    assert EC.purge(h) == [] and EC.parked(h) == []


# ── a workspace load and what the save left out ──

def _zip_of(rows, **members) -> bytes:
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("session.json", "{}")
        for name, text in members.items():
            z.writestr(name, text)
        if rows is not None:
            z.writestr("omitted.json", rows if isinstance(rows, (str, bytes)) else json.dumps(rows))
    return buf.getvalue()


def _load(app, data):
    r = TestClient(app).post("/api/workspace/load", headers={"X-Ghost-Key": "table-test-key"}, files={"file": ("w.zip", data)})
    return r.status_code, r.json()


def _files(box):
    return {p.relative_to(box).as_posix() for p in box.rglob("*") if p.is_file() or p.is_symlink()}


@pytest.fixture
def work(tmp_path):
    app, agent, box = _agent_app(tmp_path)
    agent.context.scratchpad._data = {}
    agent.context.sandbox_manager = None
    agent.context.llm_client.foreground_requests = 0
    agent.agent_semaphore = None
    return SimpleNamespace(app=app, box=box)


def test_save_then_load_keeps_what_the_save_left_out(work, monkeypatch):
    """Fails where the load removes the large film: the save had left it out, so it existed nowhere else."""
    from ghost_agent.api import routes as R
    box, mb = work.box, 1024 * 1024
    assert R._NOT_ERASED_YET == EC.PARKED
    monkeypatch.setattr(R, "_MAX_WORKSPACE_SAVE_BYTES", 2 * mb)
    waits = box / (EC.PARKED + "20261228T120000Z")
    deep = box.joinpath(*["d"] * (R._MAX_LOAD_PATH_DEPTH + 3))
    for d in (box / "films/old", waits, deep):
        d.mkdir(parents=True)
    for name, size in (("films/ferry.mp4", 3 * mb), ("films/old/a.txt", 3), ("b.txt", 4), (f"{waits.name}/erased.txt", 5)):
        (box / name).write_bytes(b"x" * size)
    (deep / "deep.txt").write_text("deep")
    saved = TestClient(work.app).post("/api/workspace/save", headers={"X-Ghost-Key": "table-test-key"}, json={}).content
    assert b"erased.txt" not in saved
    (box / "b.txt").write_text("changed since")
    (box / "films/old/since.txt").write_text("since")
    os.chmod(box / "films", 0o555)
    code, body = _load(work.app, saved)
    assert code == 200 and body["status"] == "success", body
    assert _files(box) == {"films/ferry.mp4", "films/old/a.txt", "b.txt", f"{waits.name}/erased.txt",
                           (deep / "deep.txt").relative_to(box).as_posix()}
    assert (box / "films/ferry.mp4").stat().st_size == 3 * mb and (box / "b.txt").read_text() == "xxxx"
    assert "films/ferry.mp4" in body["kept_files"] and "films/ferry.mp4" in body["note"] and waits.name in body["kept"]


BAD = ["../out.txt", "/etc/hosts", "", ".", "a/../../out.txt", "a//b", "a\x00b", 7, None, ["x"], "link/out.txt", "link", "link/", "x" * 9000]


def test_a_foreign_list_can_only_keep_files_of_the_workspace(work, tmp_path):
    """Fails where a list in somebody's zip reaches outside, follows a link, or stops the load."""
    box, out = work.box, tmp_path / "outside"
    out.mkdir()
    (out / "out.txt").write_text("mine")
    (tmp_path / "out.txt").write_text("mine")
    os.symlink(out, box / "link")
    (box / "old.txt").write_text("old")
    (box / "a").mkdir()
    (box / "a/keep.txt").write_text("keep")
    rows = [{"path": p} for p in BAD] + ["odd", 5, {}, {"path": "a/keep.txt"}, {"path": "a"}, {"path": "not/here.txt"}]
    code, body = _load(work.app, _zip_of(rows, **{"sandbox/a/keep.txt": "from the zip", "sandbox/a/new.txt": "new"}))
    assert code == 200 and body["kept_files"] == ["a/keep.txt"], body
    assert _files(box) == {"a/keep.txt", "a/new.txt"} and (box / "a/keep.txt").read_text() == "keep"
    assert [u["path"] for u in body["unrestored"]] == ["a/keep.txt"] and body["status"] == "partial"
    assert (out / "out.txt").read_text() == (tmp_path / "out.txt").read_text() == "mine"


def test_a_file_one_level_too_deep_for_a_zip_stays(work):
    """Fails where a file is left out for its depth, named, and then removed by the load."""
    from ghost_agent.api import routes as R
    deep = work.box.joinpath(*["d"] * R._MAX_LOAD_PATH_DEPTH)
    deep.mkdir(parents=True)
    (deep / "x.txt").write_text("deep")
    saved = TestClient(work.app).post("/api/workspace/save", headers={"X-Ghost-Key": "table-test-key"}, json={}).content
    code, body = _load(work.app, saved)
    assert code == 200 and (deep / "x.txt").read_text() == "deep", body


def test_another_spelling_of_the_name_still_keeps_it(work):
    """Fails where the answer says that a file stayed and the load removed it (a disk that folds the case)."""
    (work.box / "Films").mkdir()
    (work.box / "Films/Ferry.mp4").write_text("only here")
    code, body = _load(work.app, _zip_of([{"path": "films/ferry.MP4"}], **{"sandbox/b": "b"}))
    assert code == 200 and _files(work.box) == ({"b", "Films/Ferry.mp4"} if body["kept_files"] else {"b"})


def test_a_list_with_too_many_steps_is_refused(work, monkeypatch):
    """Fails where a foreign list keeps the disk busy for minutes."""
    from ghost_agent.api import routes as R
    monkeypatch.setattr(R, "_MAX_LOAD_COMPONENTS", 50)
    (work.box / "film.mp4").write_text("only here")
    code, _b = _load(work.app, _zip_of([{"path": f"a/b/{n}"} for n in range(20)], **{"sandbox/b": "b"}))
    assert code == 413 and _files(work.box) == {"film.mp4"}


def test_nothing_is_written_into_what_an_erase_left(work):
    """Fails where a zip puts files into the folder that waits for its copy."""
    name = EC.PARKED + "20261228T120000Z"
    (work.box / name).mkdir()
    code, body = _load(work.app, _zip_of(None, **{f"sandbox/{name}/x": "x", f"sandbox/{name.upper()}/y": "y", "sandbox/b": "b"}))
    assert code == 200 and _files(work.box) == {"b"} and body["skipped_members"] == 2


@pytest.mark.parametrize("rows", ["{torn", b"\xff\xfe", "[" * 100000])
def test_a_list_that_cannot_be_read_refuses_the_load(work, rows):
    """Fails where the load goes on without knowing what exists only in the workspace."""
    (work.box / "film.mp4").write_text("only here")
    code, body = _load(work.app, _zip_of(rows, **{"sandbox/b": "b"}))
    assert code == 400 and "Nothing was changed" in json.dumps(body) and _files(work.box) == {"film.mp4"}


def test_a_zip_without_the_list_replaces_the_workspace(work):
    """Fails where the ordinary load leaves old files behind."""
    (work.box / "a").mkdir()
    (work.box / "a/old.txt").write_text("old")
    code, body = _load(work.app, _zip_of(None, **{"sandbox/b": "b"}))
    assert code == 200 and body["status"] == "success" and _files(work.box) == {"b"} and body["kept_files"] == []


def test_without_the_folder_for_the_copy_nothing_is_erased(home, monkeypatch):
    """Fails where a full disk turns the erase that can be undone into one that cannot."""
    h, before = home.path, _tree(home.path)

    def no(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(EC, "open_copy", no)
    for i in range(EA.MAX_STARTS):
        rep = _erase(h) if i == 0 else EA.run_if_requested(h)
        assert not rep["ok"] and "NOTHING was erased" in EA.summary(rep) and rep["final"] is (i == EA.MAX_STARTS - 1)
    assert EA.run_if_requested(h) is None
    assert {r for r, b in before.items() if _tree(h).get(r) != b} == set()


def test_the_history_stays_when_the_database_could_not_be_copied(home, monkeypatch):
    """Fails where the requests in the projects are removed although their one copy could not be made."""
    h, real = home.path, EC.sqlite3.connect
    with monkeypatch.context() as m:
        m.setattr(EC.sqlite3, "connect", lambda p, **k: (_ for _ in ()).throw(EC.sqlite3.OperationalError("disk I/O error"))
                  if ".partial" in str(p) else real(p, **k))
        rep = _erase(h)
    assert rep["failed"] == [EA.HISTORY_STEP] and SECRET in _asks(h, home.pid)
    assert EA.run_if_requested(h)["failed"] == [] and SECRET not in _asks(h, home.pid)
    _undo(h)
    assert SECRET in _asks(h, home.pid)


def test_an_old_change_log_goes_only_once_it_is_copied(home, monkeypatch):
    """Fails where an earlier version of a project's change log is deleted although its copy failed."""
    from ghost_agent.memory.projects import CHANGES_FILE_HEADER
    h, real = home.path, EC._copy_whole
    old = h / "system/file_versions" / home.pid / "PROJECT_CHANGES.md@1"
    old.parent.mkdir(parents=True)
    old.write_text(CHANGES_FILE_HEADER + SECRET)
    with monkeypatch.context() as m:
        m.setattr(EC, "_copy_whole", lambda p, to: (_ for _ in ()).throw(OSError(28, "No space left")) if "CHANGES" in p.name
                  else real(p, to))
        for _ in range(2):
            rep = _erase(h) if old.exists() and not (h / "system" / EA.REQUEST_NAME).exists() else EA.run_if_requested(h)
            assert old.exists() and rep["failed"] == [old.relative_to(h).as_posix()]
    assert EA.run_if_requested(h)["failed"] == [] and not old.exists()
    assert _undo(h)["ok"] and SECRET in old.read_text()


def test_deleting_the_copy_deletes_what_waited_beside_it(home, monkeypatch):
    """Fails where "delete the erased copy for good" leaves the part that never got into it."""
    h = home.path
    with monkeypatch.context() as m:
        _full(m, "user_profile.json")
        _erase(h)
    assert EC.purge(h, everything=True) == [] and EC.parked(h) == []
    assert not any(b"pomegranate" in p.read_bytes() for p in h.rglob("*") if p.is_file())


def test_the_output_file_is_copied_before_it_is_emptied(home, tmp_path):
    """Fails where what the agent printed is in no copy, or where the file moves away under the running agent."""
    h, outs = home.path, [home.path / "system/agent.out", tmp_path / "agent.err"]
    fds = []
    for p in outs:
        p.write_text(SECRET)
        fds.append(os.open(p, os.O_WRONLY | os.O_APPEND))
    EA.request(h, False)
    EA.run_if_requested(h, streams=fds)
    for p, fd in zip(outs, fds):
        os.write(fd, b"new")
        os.close(fd)
        assert p.read_text() == "new"
    kept = [p.read_text() for p in (h / EC.FOLDER).rglob("*") if p.is_file() and p.suffix in (".out", ".err")]
    assert kept and set(kept) == {SECRET} and len(kept) == 3               # the inner one twice: as a file and as output


def test_folders_come_back_with_their_permissions(home):
    """Fails where an empty folder is lost, or a private folder is open to others after the undo."""
    h = home.path
    (h / "system/private/deep").mkdir(parents=True)
    (h / "system/private/deep/k").write_text("key")
    (h / "system/empty").mkdir()
    for p, mode in (("system/private/deep", 0o500), ("system/private", 0o700), ("system/empty", 0o711)):
        os.chmod(h / p, mode)
    _erase(h)
    assert not (h / "system/private").exists() and not (h / "system/empty").exists()
    (h / "system/private").mkdir(mode=0o755)                      # made again since
    _undo(h)
    assert [os.stat(h / p).st_mode & 0o777 for p in ("system/private/deep", "system/private", "system/empty")] == [0o500, 0o700, 0o711]
    os.chmod(h / "system/private/deep", 0o700)


# ── the undo, asked for again ──

def test_a_second_request_goes_on_with_the_undo_that_has_begun(home, say, monkeypatch):
    """Fails where asking again in the middle starts over: the half that was back went aside as "newer data", and the
    newer data was put in use, with "undone" as the answer."""
    h, before = home.path, _tree(home.path)
    _erase(h)
    first = EC.copies(h)[0]["id"]
    (h / PROFILE).write_text("made since")
    real, n = EC.move, []

    def dies(src, dst, lift=True, across=True):
        n.append(src)
        if len(n) == 9:
            raise KeyboardInterrupt
        return real(src, dst, lift, across)
    with monkeypatch.context() as m:
        m.setattr(EC, "move", dies)
        with pytest.raises(KeyboardInterrupt):
            _undo(h)
    begun = EC.unfinished(h)
    assert begun["copy"] == first
    say("undo the erase")
    assert "goes on with it" in _kb(_w(home), "undo_erase_all")
    assert EC.unfinished(h) == begun
    say("Delete the erased copy for good.")
    assert _kb(_w(home), "delete_erased_copy", quote="Delete the erased copy for good.").reason_code == "erase_undo_unfinished"
    r = _script(h, "--delete")
    assert r.returncode == 1 and "not finished" in r.stderr
    EC.purge(h, everything=True)
    r = _script(h, "--restore")
    assert r.returncode == 0 and "it goes on" in r.stdout
    after = _tree(h)
    assert {r for r, b in before.items() if after.get(r) != b and "PROJECT_CHANGE" not in r} == set()
    assert [p.read_text() for p in (h / EC.FOLDER).rglob("user_profile.json")] == ["made since"]


def test_a_second_undo_after_a_finished_one_changes_nothing(home, say):
    """Fails where "undo the erase", said twice, puts the newer data back in use the second time."""
    h = home.path
    _erase(h)
    (h / PROFILE).write_text("made since")
    _undo(h)
    since = EC.copies(h)[0]["id"]
    say("undo the erase")
    out = _kb(_w(home), "undo_erase_all")
    assert out.reason_code == "erase_no_copy" and since in out and EA.run_if_requested(h) is None
    r = _script(h, "--restore")
    assert r.returncode == 1 and since in r.stderr and (h / PROFILE).read_text() == SECRET + "\n"
    assert "ACCEPTED" in _kb(_w(home), "undo_erase_all", which=since)


def test_a_full_disk_does_not_stop_the_undo_between_two_steps(home, monkeypatch):
    """Fails where the step reached cannot be written down once files have moved: the agent then ran on, and the next
    start did the step before over again. Either nothing has moved, or the next step needs no room."""
    h, before = home.path, _tree(home.path)
    _erase(h)
    real = EC._write
    with monkeypatch.context() as m:
        m.setattr(EC, "_write", lambda p, d: (_ for _ in ()).throw(OSError(28, "No space left")) if p.name.endswith(".join")
                  else real(p, d))
        rep = _undo(h)
        assert "could not begin" in EA.summary(rep) and not EC.unfinished(h) and not (h / PROFILE).exists()
    EC.request_restore(h, EC.copies(h)[0]["id"])

    def full_after(p, d):
        if d.get("phase") == "aside" or (d.get("phase") in ("back", "join") and p.name != EC.RESTORE_NAME):
            return real(p, d)
        raise OSError(28, "No space left")
    monkeypatch.setattr(EC, "_write", full_after)
    assert EA.run_if_requested(h)["ok"]
    after = _tree(h)
    assert {r for r, b in before.items() if after.get(r) != b and "PROJECT_CHANGE" not in r} == set()
    assert not list((h / "system").glob(EC.RESTORE_NAME + "*"))


def test_an_erase_asked_for_in_the_middle_of_an_undo_waits_for_its_end(home, monkeypatch):
    """Fails where the erase begins on half an undo: the rest of the old data stayed in a copy nobody could name."""
    h = home.path
    _erase(h)
    with monkeypatch.context() as m:
        m.setattr(EC._Restore, "join", lambda *a: (_ for _ in ()).throw(ValueError("odd")))
        (h / "system/new.jsonl").write_text("made since")
        assert "halfway" in _undo(h)
        EA.request(h, False)
        assert "halfway" in EA.run_if_requested(h) and (h / PROFILE).exists()
    rep = EA.run_if_requested(h)
    assert rep["ok"] and "undo" not in rep and not (h / PROFILE).exists()
    assert EC.choose(h)[0]["id"] == rep["copy"]


def test_a_full_disk_at_the_end_of_an_erase_does_not_stop_the_start(home, monkeypatch):
    """Fails where the end date of an older copy cannot be written and that ends every start."""
    h = home.path
    _erase(h)
    (h / PROFILE).write_text("made since")
    _undo(h)
    monkeypatch.setattr(EC, "_write", lambda p, d: (_ for _ in ()).throw(OSError(28, "No space left")))
    rep = _erase(h)
    assert rep["ok"] and "end date could not be written" in EA.summary(rep) and EA.run_if_requested(h) is None


# ── clocks, long paths, protected projects ──

def test_the_dates_move_with_the_clock(home, monkeypatch):
    """Fails where a clock that is set forward deletes the copy at once, or one that is set back keeps it for years, or
    where setting it right again leaves a trace."""
    h = home.path
    _erase(h)
    seen = _hours(h, monkeypatch, [(3600, 30 * 86400), (3600, -30 * 86400), (3600, -400 * 86400), (6 * 86400, 400 * 86400),
                                   (86400, 0)])
    assert [n for n, _ in seen] == [1, 1, 1, 1, 1, 0] and [d for _, d in seen[:5]] == [7.0, 7.0, 6.9, 6.9, 0.9]


def test_a_clock_set_right_days_later_leaves_the_seven_days(home, monkeypatch):
    """Fails where a day too many, taken back only after three days, stays in the end date."""
    h = home.path
    _erase(h)
    seen = _hours(h, monkeypatch, [(3600, 86400), (3 * 86400, 0), (3600, -86400)])
    assert [d for _, d in seen] == [7.0, 7.0, 4.0, 3.9]


def test_a_path_too_long_for_the_system_is_neither_lost_nor_in_the_way(home):
    """Fails where a folder that can only be opened step by step counts as empty and its copy is thrown away."""
    h, name = home.path, "d" * 200
    monster = h / "sandbox/deep"
    monster.mkdir()
    fd = os.open(monster, os.O_RDONLY)
    for _ in range(8):
        os.mkdir(name, dir_fd=fd)
        nxt = os.open(name, os.O_RDONLY, dir_fd=fd)
        os.close(fd)
        fd = nxt
    f = os.open("f.txt", os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=fd)
    os.write(f, b"deep")
    os.close(f)

    def found():
        at = os.open(monster, os.O_RDONLY)
        for _ in range(8):
            at = os.open(name, os.O_RDONLY, dir_fd=at)
        return os.read(os.open("f.txt", os.O_RDONLY, dir_fd=at), 9)
    for p in list(h.glob("sandbox/*")):
        if p != monster:
            shutil.rmtree(p)
    _erase(h, True)
    assert not monster.exists() and EC._has_files(next((h / EC.FOLDER).iterdir()) / "data/sandbox")
    assert _undo(h)["ok"] and found() == b"deep"
    _erase(h, True)
    assert EC.purge(h, everything=True) == [] and not list((h / EC.FOLDER).iterdir())


@pytest.mark.parametrize("disk", ["same", "another"])
def test_a_released_project_goes_and_comes_back_protected(home, monkeypatch, disk):
    """Fails where the write protection stops the move, or is lost by it."""
    h, real = home.path, os.rename
    d = h / "sandbox/projects" / home.pid
    flagged = hasattr(os, "lchflags")
    if disk == "another":
        def rename(a, b, **kw):
            if ".partial" not in str(a) and "sandbox" in str(a):
                raise OSError(18, "Cross-device link")
            return real(a, b, **kw)
        monkeypatch.setattr(os, "rename", rename)
    os.chmod(d / "a.txt", 0o444)
    os.chmod(d, 0o555)
    if flagged:
        for p in (d / "a.txt", d):
            os.lchflags(p, stat.UF_IMMUTABLE)
    try:
        rep = _erase(h, True)
        assert rep["failed"] == rep["not_yet"] == rep["in_use"] == [] and not d.exists()
        assert _undo(h)["failed"] == []
        assert (d / "a.txt").read_text() == "chart" and os.stat(d).st_mode & 0o777 == 0o555
        assert not flagged or os.stat(d / "a.txt").st_flags & stat.UF_IMMUTABLE
        assert not [p for p in h.rglob("*.partial")]
        _erase(h, True)
        assert EC.purge(h, everything=True) == [] and not list((h / EC.FOLDER).iterdir())
    finally:
        for p in list(h.rglob("*")):
            if flagged and not p.is_symlink():
                os.lchflags(p, 0)
            if p.is_dir() and not p.is_symlink():
                os.chmod(p, 0o700)


# ── a power cut at every single change of the disk ──

CALLS = ("rename", "replace", "unlink", "rmdir", "mkdir", "chmod")


def _small(h: Path) -> None:
    for rel in ("system/diary.jsonl", "system/a/deep/x.json", "system/memory/facts.bin", PROFILE, "quarantine/f", "outside_files.json",
                "system/activity.jsonl", "system/head_saves/big"):
        (h / rel).parent.mkdir(parents=True, exist_ok=True)
        (h / rel).write_text(f"old {rel}\n")
    (h / "system/ghost-agent.log").write_text("old log\n")
    (h / "sandbox/work").mkdir(parents=True)
    (h / "sandbox/work/w.txt").write_text("old work\n")
    SessionStore(h / "system/sessions").append_turn("s1", [U("old words")], "Noted.")


def _all_bytes(h: Path) -> bytes:
    return b"\n".join(p.read_bytes() for p in h.rglob("*") if p.is_file())


@pytest.mark.parametrize("what", ["erase", "undo", "undo of a copy with a rest", "for another disk"])
def test_a_cut_at_every_change_of_the_disk_loses_nothing(tmp_path, monkeypatch, what):
    """Fails where one moment exists at which a file is neither in use nor kept, or from which the next start does not
    get to the end."""
    monkeypatch.setattr(EA, "_discard_container", lambda box: None)
    monkeypatch.setattr(EC, "_render_projects", lambda home: None)
    real_rename = os.rename
    base = tmp_path / "base"
    _small(base)
    texts = [b"old " + r.encode() for r in ("system/diary.jsonl", "system/a/deep/x.json", "system/memory/facts.bin", PROFILE,
                                            "quarantine/f", "outside_files.json", "work", "words", "log")]
    news = [b"new facts", b"new words", b"new work"]
    if what.startswith("undo"):
        with monkeypatch.context() as m:
            if "rest" in what:
                _full(m, "facts.bin", "outside_files.json")
            _erase(base, True)
        (base / "system/memory/facts.bin").write_text("new facts\n")
        (base / "sandbox/work").mkdir()
        (base / "sandbox/work/w.txt").write_text("new work\n")
        SessionStore(base / "system/sessions").append_turn("s2", [U("new words")], "Yes.")
    elif what == "for another disk":
        def far(a, b, **kw):
            if ".partial" not in str(a) and "erased_copies" in str(b) and "/sandbox/" in str(a):
                raise OSError(18, "Cross-device link")
            return real_rename(a, b, **kw)
        monkeypatch.setattr(os, "rename", far)
    originals = {c: getattr(os, c) for c in CALLS}
    n, at = [0], [None]

    def counted(fn):
        def call(*a, **k):
            n[0] += 1
            if n[0] == at[0]:
                raise KeyboardInterrupt
            return fn(*a, **k)
        return call

    def go(h):
        if what.startswith("undo"):
            EC.request_restore(h, EC.choose(h)[0]["id"]) if not list((h / "system").glob(EC.RESTORE_NAME)) else None
        elif not (h / "system" / EA.REQUEST_NAME).exists():
            EA.request(h, True)
        return EA.run_if_requested(h)
    cut = 0
    while True:
        cut += 1
        h = tmp_path / f"h{cut}"
        shutil.copytree(base, h)
        for f in h.glob("system/*request.json"):
            f.unlink()
        n[0], at[0] = 0, cut
        with monkeypatch.context() as m:
            for c in CALLS:
                m.setattr(os, c, counted(originals[c]))
            try:
                go(h)
                ended = True
            except KeyboardInterrupt:
                ended = False
        have = _all_bytes(h)
        for t in texts + (news if what.startswith("undo") else []):
            assert t in have, (cut, t)
        if not ended:
            rep = go(h)
            if rep is None or rep.get("only_settled"):
                rep = {"ok": True}              # it had come to its end
            assert rep["ok"], (cut, rep)
        have = _all_bytes(h)
        for t in texts + (news if what.startswith("undo") else []):
            assert t in have, (cut, t)
        if what.startswith("undo"):
            assert (h / "system/memory/facts.bin").read_text() == "old system/memory/facts.bin\n", cut
            assert (h / "sandbox/work/w.txt").read_text() == "old work\n" and (h / "outside_files.json").exists(), cut
            assert SessionStore(h / "system/sessions").get("s1") and SessionStore(h / "system/sessions").get("s2"), cut
        else:
            live = b"".join(p.read_bytes() for p in h.rglob("*") if p.is_file() and EC.FOLDER not in p.parts)
            assert b"old " not in live, cut
        shutil.rmtree(h)
        if ended:
            break
    assert cut > 30


def test_another_disk_is_copied_whole_or_not_at_all(tmp_path, monkeypatch):
    """Fails where the workspace is a link to another disk: a rename cannot cross it."""
    (tmp_path / "a/d").mkdir(parents=True)
    (tmp_path / "a/d/f").write_text("x")
    os.symlink("/nowhere", tmp_path / "a/d/l")
    real = os.rename

    def rename(a, b):
        if ".partial" not in str(a):
            raise OSError(18, "Cross-device link")
        return real(a, b)
    monkeypatch.setattr(os, "rename", rename)
    EC.move(tmp_path / "a/d", tmp_path / "b/d")
    assert (tmp_path / "b/d/f").read_text() == "x" and os.readlink(tmp_path / "b/d/l") == "/nowhere"
    assert not (tmp_path / "a/d").exists() and [p.name for p in (tmp_path / "b").iterdir()] == ["d"]


def test_an_older_version_reads_no_erase_in_an_undo(home):
    """Fails where a rollback between the request and the start makes the previous version erase everything again."""
    h = home.path
    _erase(h)
    EC.request_restore(h, EC.copies(h)[0]["id"])
    assert not (h / "system" / EA.REQUEST_NAME).exists()


def _w(home):
    ctx = SimpleNamespace(memory_dir=home.path / "system/memory", llm_client=None, sandbox_manager=None)
    return SimpleNamespace(agent=SimpleNamespace(context=ctx))


def test_the_owner_undoes_it_by_saying_so(home, say):
    """Fails where only a script can undo."""
    _erase(home.path)
    say("undo the erase")
    out = _kb(_w(home), "undo_erase_all")
    assert "ACCEPTED" in out and EA.run_if_requested(home.path)["undo"]
    assert (home.path / "system/memory/user_profile.json").read_text() == SECRET + "\n"
    assert _kb(_w(home), "undo_erase_all").reason_code == "erase_no_copy"


def test_the_owner_has_the_copy_deleted_sooner(home, say):
    """Fails where an owner who erased for privacy must wait 7 days, or a call without their words does it."""
    _erase(home.path)
    say("Delete the erased copy for good.")
    assert _kb(_w(home), "delete_erased_copy", quote="yes").reason_code == "erase_quote_missing" and EC.copies(home.path)
    assert "DELETED for good" in _kb(_w(home), "delete_erased_copy", quote="Delete the erased copy for good.")
    assert not list((home.path / EC.FOLDER).iterdir())


def test_the_call_passes_for_good_on(home, say):
    say("Delete everything for good.")
    out = _kb(_w(home), "erase_all", quote="Delete everything for good.", for_good="yes")
    assert "cannot be undone" in out
    EA.run_if_requested(home.path)
    assert EC.copies(home.path) == []


def _script(h, *args):
    env = dict(os.environ, GHOST_HOME=str(h), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(ROOT / "scripts/undo_erase.py"), *args], capture_output=True, text=True, env=env, timeout=60)


def test_the_script_undoes_it_with_the_agent_stopped(home):
    """Fails where the undo needs a model that answers."""
    h = home.path
    assert "No erased data" in _script(h).stdout
    _erase(h)
    assert EC.copies(h)[0]["id"] in _script(h).stdout
    r = _script(h, "--restore")
    assert r.returncode == 0 and "undone" in r.stdout, r.stdout + r.stderr
    assert (h / "system/memory/user_profile.json").read_text() == SECRET + "\n"
    _erase(h)
    assert _script(h, "--delete").returncode == 0 and EC.copies(h) == []


def test_the_script_leaves_it_to_a_running_agent(home):
    """Fails where the script moves files under a process that has them open."""
    from ghost_agent.memory.store_lock import acquire_writer_lock, release_writer_lock
    h = home.path
    _erase(h)
    acquire_writer_lock(h / "system/memory", "test")
    try:
        r = _script(h, "--restore")
    finally:
        release_writer_lock(h / "system/memory")
    assert "next start" in r.stdout and not (h / "system/memory/user_profile.json").exists()
    assert EA.run_if_requested(h)["undo"]


# ── 2. a batch of pictures ───────────────────────────────────────────────

class _VisionNode:
    def __init__(self, slots, takes):
        self.slots, self.takes, self.live, self.peak = slots, takes, 0, 0

    async def get(self, path, timeout=None):
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"total_slots": self.slots})

    async def post(self, path, json=None, **kw):
        self.live += 1
        self.peak = max(self.peak, self.live)
        try:
            await asyncio.sleep(self.takes)
        finally:
            self.live -= 1
        body = {"choices": [{"message": {"content": "a red boat"}, "finish_reason": "stop"}]}
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: body, headers={}, text="")


@pytest.fixture
def looks(monkeypatch, tmp_path):
    """``looks(n, takes, per_round)``: n pictures sent at once to a node that reads 3 at a time; the time scale is 1/200.
    ``then``: the first three are the owner's, sent once the others are in line."""
    from PIL import Image

    def run(n, takes, per_round, bound=None, timeout=None, who="req-elena-1", then=False):
        if timeout is not None:
            monkeypatch.setattr(V, "_VISION_TIMEOUT_S", timeout)
        monkeypatch.setattr(L, "_STAND_BACK_LOOK_S", 0.01)
        client = LLMClient(upstream_url="http://127.0.0.1:9")
        node = _VisionNode(3, takes)
        client.vision_clients = [{"url": "http://127.0.0.1:7", "model": "Eye", "client": node}]
        if bound is not None:
            monkeypatch.setattr(L, "QUEUE_WAIT_MAX_S", bound)
        monkeypatch.setattr(L, "_MIN_ACQUIRE", 0.01)
        monkeypatch.setenv("GHOST_NODE_SLOT_WAIT_S", str(per_round))
        names = []
        for i in range(n):
            names.append(f"p{i:02d}.png")
            Image.new("RGB", (8, 8), (i, 0, 0)).save(tmp_path / names[-1])

        async def look(x, rid):
            request_id_context.set(rid)                 # (each look is a task: its own context)
            out = await V.tool_vision_analysis(action="describe_picture", target=x, llm_client=client,
                                               sandbox_dir=tmp_path)
            read.append(x)
            return out
        read = []

        async def go():
            batch = [asyncio.create_task(look(x, who)) for x in names[3 if then else 0:]]
            if then:
                await asyncio.sleep(takes / 2)
                batch = [asyncio.create_task(look(x, "req-elena-2")) for x in names[:3]] + batch
            out = await asyncio.gather(*batch)
            assert not client._node_waiting["http://127.0.0.1:7"] and not client._node_behind["http://127.0.0.1:7"]
            return out
        out = asyncio.run(go())
        return (names, out, node, read) if then else (names, out, node)
    return run


@pytest.mark.parametrize("who", ["req-elena-1", "sub-ptask-abc-1"])
def test_every_picture_of_a_large_batch_is_read(looks, who):
    """Fails where the wait is the same for the first and the seventeenth (the last six were dropped after 90 s), or
    where a round in the line is priced below what one answer takes. In production seconds: an answer 135, the node's
    wait 90, an answer's limit 300, the most a line may take 780."""
    _names, out, node = looks(17, 135 / 200, 90 / 200, bound=780 / 200, timeout=300 / 200, who=who)
    assert ["a red boat" in o for o in out] == [True] * 17 and node.peak == 3


@pytest.mark.parametrize("who,first", [("sub-ptask-abc-1", True), ("sched-abc", True), ("req-elena-1", False)])
def test_the_owners_pictures_go_before_an_unattended_batch(looks, who, first):
    """Fails where the line is first come first served whoever waits: a picture sent behind a task's seventeen waited
    343 s. Three are being looked at, so the owner's three are the next; two batches of the owner keep their order."""
    names, out, node, read = looks(14, 0.15, 0.25, who=who, then=True)
    assert all("a red boat" in o for o in out) and node.peak == 3
    assert (max(read.index(n) for n in names[:3]) < 6) is first


def test_an_unattended_call_that_gets_no_turn_says_so_in_time(looks):
    """Fails where a call that lets others go first waits past the end of its wait."""
    t = time.monotonic()
    _names, out, _node = looks(6, 1.0, 0.1, bound=0.2, who="sched-abc")
    unread = [o for o in out if "a red boat" not in o]
    assert len(unread) == 3 and all(o.reason_code == "vision_node_busy" for o in unread) and time.monotonic() - t < 3


def test_a_picture_that_got_no_turn_says_which_and_that_the_node_is_busy(looks):
    """Fails where a queue is called "offline … does not support images", or the unread one is not named."""
    names, out, _node = looks(6, 0.6, 0.1, bound=0.2)
    unread = [(n, o) for n, o in zip(names, out) if "a red boat" not in o]
    assert len(unread) == 3
    for name, o in unread:
        assert o.reason_code == "vision_node_busy" and f"NOT READ: {name}" in o and "BUSY" in o and "again" in o
        assert "does not support images" not in o


def test_the_wait_grows_with_the_line_and_has_an_end(monkeypatch):
    """Fails where a long line parks a request past its own deadline."""
    from ghost_agent.tools import image_gen
    monkeypatch.setattr(image_gen, "_request_time_left", lambda: None)
    assert L.queue_wait_s(900, 0, 3) == 780 and L.queue_wait_s(90, 0, 3) == 90 and L.queue_wait_s(90, 14, 3) == 450 and L.queue_wait_s(90, 900, 3) == 780
    monkeypatch.setattr(image_gen, "_request_time_left", lambda: 200.0)
    assert L.queue_wait_s(90, 14, 3) == 140


async def test_a_stopped_call_leaves_the_line():
    """Fails where the place of a cancelled call still counts, or its slot is never given back."""
    client = LLMClient(upstream_url="http://127.0.0.1:9")
    node = {"url": "http://127.0.0.1:7", "model": "Eye", "client": _VisionNode(1, 0)}

    async def waits():
        async with client._node_slot(node, wait_timeout=30):
            pass
    async with client._node_slot(node, wait_timeout=1):
        t = asyncio.create_task(waits())
        await asyncio.sleep(0.05)
        assert client._node_waiting[node["url"]] == 1
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert client._node_waiting[node["url"]] == 0
    async with client._node_slot(node, wait_timeout=0.2):
        pass


# ── 3. uploads ───────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def iface():
    import interface.server as server
    return server


def test_both_servers_state_one_limit(iface):
    """Fails where one of the two is raised alone: the other refuses what the first let through."""
    assert iface.MAX_UPLOAD_BYTES == BL.UPLOAD_LIMIT_BYTES == BL.max_upload_bytes() == 1024 ** 3
    assert iface.MAX_HELD_UPLOAD_BYTES == BL.WORKSPACE_LOAD_LIMIT_BYTES
    from ghost_agent.api import routes
    assert routes._MAX_UPLOAD_BYTES == BL.WORKSPACE_LOAD_LIMIT_BYTES


def _peak(fn):
    import tracemalloc
    tracemalloc.start()
    try:
        out = fn()
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


class _Zeros(io.RawIOBase):
    """A file of ``n`` bytes that is never in memory."""
    def __init__(self, n):
        self.n, self.at = n, 0

    def readable(self):
        return True

    def seek(self, to, whence=0):
        self.at = to if whence == 0 else self.at + to if whence == 1 else self.n + to
        return self.at

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def read(self, k=-1):
        k = min(self.n - self.at, k if k and k > 0 else self.n)
        self.at += k
        return b"\0" * k


def _upload(n, name="film.bin"):
    from starlette.datastructures import UploadFile
    return UploadFile(_Zeros(n), size=n, filename=name)


def _agent_app(tmp_path):
    from ghost_agent.api.app import create_app
    app = create_app()
    app.state.args = SimpleNamespace(api_key="table-test-key")
    box = (tmp_path / "sandbox").resolve()
    box.mkdir(exist_ok=True)
    from unittest.mock import MagicMock
    agent = MagicMock()
    agent.context.sandbox_dir, agent.context.args.api_key = box, "table-test-key"
    agent.context.project_store = agent.context.current_project_id = None
    app.state.agent = agent
    return app, agent, box


def test_the_agent_writes_an_upload_without_holding_it(tmp_path, monkeypatch):
    """Fails where the whole file is read into memory first: 1 GB beside the model server."""
    from ghost_agent.api import routes as R
    _app, agent, box = _agent_app(tmp_path)
    monkeypatch.setattr(R, "get_agent", lambda _r: agent)
    req = SimpleNamespace(headers={}, query_params={}, app=None)
    n = 130 * 1024 * 1024
    out, peak = _peak(lambda: asyncio.run(R.upload_file(req, file=_upload(n))))
    assert out["status"] == "success" and (box / "film.bin").stat().st_size == n and peak < 20 * 1024 * 1024
    assert [p.name for p in box.iterdir()] == ["film.bin"]


def test_the_page_server_sends_an_upload_on_without_holding_it(iface, monkeypatch):
    """Fails where the proxy joins the whole file before it sends it."""
    import httpx
    got = {"n": 0}

    class Agent(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            got["timeout"] = request.extensions["timeout"]["read"]
            async for chunk in request.stream:
                got["n"] += len(chunk)
            return httpx.Response(200, json={"status": "success", "filename": "film.bin"})
    n = 130 * 1024 * 1024

    async def go():
        async with httpx.AsyncClient(transport=Agent()) as c:
            monkeypatch.setattr(iface, "_get_http_client", lambda: c)
            return await iface.upload_proxy(file=_upload(n), request=SimpleNamespace(headers={}))
    out, peak = _peak(lambda: asyncio.run(go()))
    assert out["filename"] == "film.bin" and got["n"] > n and peak < 20 * 1024 * 1024
    assert got["timeout"] >= 600


@pytest.mark.parametrize("which", ["agent", "page"])
@pytest.mark.parametrize("path,cap", [("/api/upload", 1024), ("/api/workspace/load", 100)])
def test_a_file_that_is_too_large_is_refused_in_words(tmp_path, iface, which, path, cap):
    """Fails where the owner reads "(2147483648 > 105906176 byte cap)", or a held body gets the streamed limit."""
    app = _agent_app(tmp_path)[0] if which == "agent" else iface.app
    key = "table-test-key" if which == "agent" else iface.GHOST_API_KEY
    head = {"X-Ghost-Key": key, "content-type": "multipart/form-data; boundary=B"}
    c = TestClient(app, raise_server_exceptions=False)
    r = c.post(path, content=b"", headers={**head, "content-length": str(cap * 1024 * 1024 + 2 * 1024 * 1024)})
    assert r.status_code == 413 and f"The file is too large ({cap + 2:,} MB): the limit is {cap:,} MB." in r.text


@pytest.mark.parametrize("which", ["agent", "page"])
def test_an_upload_the_disk_cannot_take_is_refused_first(tmp_path, iface, monkeypatch, which):
    """Fails where an upload fills the disk the databases live on."""
    app = _agent_app(tmp_path)[0] if which == "agent" else iface.app
    key = "table-test-key" if which == "agent" else iface.GHOST_API_KEY
    head = {"X-Ghost-Key": key, "content-type": "multipart/form-data; boundary=B"}
    c = TestClient(app, raise_server_exceptions=False)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=10 ** 12, used=0, free=1200 * 1024 * 1024))
    r = c.post("/api/upload", content=b"", headers={**head, "content-length": str(600 * 1024 * 1024)})
    assert r.status_code == 507 and "free disk space" in r.text
    r = c.post("/api/upload", files={"file": ("a.txt", b"hello")}, headers={"X-Ghost-Key": key})
    assert r.status_code != 507



@pytest.mark.parametrize("which", ["agent", "page"])
def test_uploads_under_way_count_until_they_end(tmp_path, iface, monkeypatch, which):
    """Fails where four uploads of 1 GB are each let in because each fits alone, or where one that ended (or was
    refused) goes on counting."""
    mod = BL if which == "agent" else iface
    held = BL._in_flight if which == "agent" else iface._uploads_in_flight
    gb = 1024 ** 3                               # room for two beside the 1 GB that stays free; the agent stores two copies
    free = (5 if which == "agent" else 3) * gb
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=10 ** 12, used=0, free=free))
    sent = []

    async def inner(scope, receive, send):
        sent.append(await call(gb))                       # the next one while this is received
        raise RuntimeError("the connection broke")
    app = mod.BodySizeLimitMiddleware(inner)

    async def call(size):
        out = []

        async def send(m):
            out.append(m)
        scope = {"type": "http", "method": "POST", "path": "/api/upload",
                 "headers": [(b"content-length", str(size).encode()),
                             (b"content-type", b"multipart/form-data; boundary=B")]}
        try:
            await app(scope, None, send)
        except RuntimeError:
            return "let in"
        return out[0]["status"]
    for _ in range(2):
        assert asyncio.run(call(gb)) == "let in" and sent == [507, "let in"] and held == []
        sent.clear()


@pytest.mark.parametrize("free,ok", [((3.5, 3.5), True), ((2.6, 2.5), True), ((9, 1.5), False), ((1.5, 9), False)])
def test_the_disk_of_the_sandbox_is_looked_at_too(tmp_path, monkeypatch, free, ok):
    """Fails where only the disk of the temp folder is asked, and the sandbox is on another one that is full."""
    import tempfile
    gb = 1024 ** 3
    app, _agent, box = _agent_app(tmp_path)
    asked = []

    def usage(p):
        asked.append(str(p))
        here = str(p) == str(box)
        assert here or str(p) == tempfile.gettempdir()
        same = free[0] == free[1]
        return SimpleNamespace(total=10 ** 12 + (0 if same or not here else 1), used=0, free=int(free[here] * gb))
    monkeypatch.setattr(shutil, "disk_usage", usage)
    c = TestClient(app, raise_server_exceptions=False)
    head = {"X-Ghost-Key": "table-test-key", "content-type": "multipart/form-data; boundary=B"}
    r = c.post("/api/upload", content=b"", headers={**head, "content-length": str(gb)})
    assert (r.status_code != 507) is ok and str(box) in asked


def test_a_save_leaves_the_largest_files_out_and_names_them(tmp_path, monkeypatch):
    """Fails where one upload over the save limit makes every workspace save answer 413."""
    import zipfile
    from ghost_agent.api import routes as R
    app, agent, box = _agent_app(tmp_path)
    agent.context.scratchpad._data = {}
    mb = 1024 * 1024
    monkeypatch.setattr(R, "_MAX_WORKSPACE_SAVE_BYTES", 2 * mb)
    (box / "films").mkdir()
    (box / "acquired_skills").mkdir()
    for name, size in (("films/ferry.mp4", 3 * mb), ("notes.txt", 5), ("films/a.bin", mb), ("b.bin", mb + 1),
                       ("acquired_skills/s.bin", mb)):
        (box / name).write_bytes(b"x" * size)
    r = TestClient(app).post("/api/workspace/save", headers={"X-Ghost-Key": "table-test-key"}, json={})
    assert r.status_code == 200 and r.headers["X-Ghost-Archive-Omitted"] == "2"
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        got = {n for n in z.namelist() if n.startswith("sandbox/") and not n.endswith("/")}
        out = json.loads(z.read("omitted.json"))
    assert got == {"sandbox/notes.txt", "sandbox/films/a.bin"}
    assert sorted(o["path"] for o in out) == ["b.bin", "films/ferry.mp4"]
    assert any("left out for its size (3 MB): a save holds 2 MB in all" in o["reason"] for o in out)


def test_the_command_line_client_names_what_a_save_left_out(tmp_path, monkeypatch):
    """Fails where the save says "saved" and the film is only missing after a load."""
    import zipfile
    from test_4rz_cli import _load
    cli = _load()
    dest, said = tmp_path / "w.zip", []

    def save(history, to):
        with zipfile.ZipFile(to, "w") as z:
            if more:
                z.writestr("omitted.json", json.dumps([{"path": "films/ferry.mp4", "reason": "left out for its size"}]))
        return 200, 1
    app = SimpleNamespace(api=SimpleNamespace(workspace_save=save), history=[], notice=lambda m, s="": said.append((m, s)))
    owner = next(c for c in vars(cli).values() if isinstance(c, type) and "cmd_save" in vars(c))
    more = True
    owner.cmd_save(app, str(dest))
    assert len(said) == 2 and "1 not in it" in said[1][0] and "films/ferry.mp4 (left out for its size)" in said[1][0]
    more = False
    owner.cmd_save(app, str(dest))
    assert len(said) == 3


# ── 4. a quiet calculation ───────────────────────────────────────────────

def _fake_proc(root: Path, rows):
    for pid, session, ticks in rows:
        (root / str(pid)).mkdir(parents=True, exist_ok=True)
        (root / str(pid) / "stat").write_text(f"{pid} (a (b) c) R 1 {session} {session} 0 -1 0 0 0 0 0 {ticks} 1 2 3 20 0\n")


def _supervisor(tmp_path, monkeypatch, rows, grows):
    """A supervisor whose container answers from ``rows`` (pid, session, ticks); ``grows`` ticks are added during the look."""
    proc = tmp_path / "proc"
    _fake_proc(proc, rows)
    monkeypatch.setattr(J, "_CPU_LOOK_S", 1)
    sup = J.SandboxJobSupervisor(SimpleNamespace(host_workspace=tmp_path))

    def _exec(cmd, timeout=30):
        t = threading.Timer(0.5, _fake_proc, (proc, [(p, s, k + g) for (p, s, k), g in zip(rows, grows)]))
        t.start()
        r = subprocess.run(["/bin/sh", "-c", shlex.split(cmd)[2].replace("/proc/", f"{proc}/")], capture_output=True, text=True)
        t.join()
        return r.stdout, r.returncode
    sup._exec = _exec
    return sup


@pytest.mark.parametrize("grows,computing", [((90, 0), True), ((10, 0), False), ((0, 500), False)])
def test_computing_is_the_jobs_own_processor_time(tmp_path, monkeypatch, grows, computing):
    """Fails where another job's work counts, or a sleeping command passes. Session 7 is the job's, 11 is another."""
    sup = _supervisor(tmp_path, monkeypatch, [(8, 7, 1000), (11, 11, 5000)], grows)
    assert sup._computing(7) is computing


def test_an_unreadable_answer_is_not_computing(tmp_path):
    """Fails where a fault of the container keeps a wedged command alive."""
    sup = J.SandboxJobSupervisor(SimpleNamespace(host_workspace=tmp_path))
    for answer in (("", 1), ("7 9", 0), ("0 900 100", 1), ("x y z", 0)):
        sup._exec = lambda cmd, timeout=30, a=answer: a
        assert sup._computing(7) is False
    assert sup._computing(None) is False


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    from test_sandbox_job_promotion import FakeSandbox, _cleanup
    monkeypatch.setenv("GHOST_SANDBOX_JOB_PROGRESS_WINDOW_S", "10")
    sup = J.SandboxJobSupervisor(FakeSandbox(tmp_path / "ws"))
    yield sup
    _cleanup(sup)


def test_a_quiet_calculation_goes_on_as_a_job_and_only_one_at_a_time(jobs, monkeypatch):
    """Fails where a long calculation piped into `tail` is killed at 600 s; and where endless loops take every place."""
    monkeypatch.setattr(jobs, "_computing", lambda pid: True)
    kw = {"workdir": "/workspace", "demux": False}
    _out, code, job = jobs.run("sleep 20 | tail", timeout=1, exec_kwargs=kw)
    assert code == 0 and job["quiet"] and job["deadline_at"] > time.time() + 60
    _out, code, second = jobs.run("sleep 21 | tail", timeout=1, exec_kwargs=kw)
    assert (code, second) == (124, None) and len(jobs.list_entries()) == 1
    from ghost_agent.tools.execute import _promoted_result
    assert "loop that never ends" in _promoted_result(job, 600, "")
    assert "loop that never ends" not in _promoted_result(dict(job, quiet=False), 600, "")


def test_a_command_that_only_waits_is_still_killed(jobs, monkeypatch):
    """Fails where the new place is given to a command that does nothing at all."""
    monkeypatch.setattr(jobs, "_computing", lambda pid: False)
    _out, code, job = jobs.run("sleep 20", timeout=1, exec_kwargs={"workdir": "/workspace", "demux": False})
    assert (code, job) == (124, None) and jobs.list_entries() == []


@pytest.mark.parametrize("computing", [True, False])
def test_a_stop_pressed_during_the_look_ends_the_command(jobs, monkeypatch, computing):
    """Fails where a stop in those three seconds is not seen: the command went on as a job, or ended as a timeout."""
    pressed = []
    monkeypatch.setattr(J, "_tool_stop_requested", lambda: bool(pressed))
    killed = []
    monkeypatch.setattr(J, "_tool_stop_note_killed", killed.append)
    monkeypatch.setattr(jobs, "_computing", lambda pid: pressed.append(pid) or computing)
    _out, code, job = jobs.run("sleep 20 | tail", timeout=1, exec_kwargs={"workdir": "/workspace", "demux": False})
    assert (code, job) == (130, None) and killed == ["execute"] and jobs.list_entries() == []


async def test_an_autopilot_task_waits_for_its_quiet_calculation_and_reads_its_result(tmp_path, jobs, monkeypatch):
    """Fails where a quiet job does not hold its task as any job does: a second turn beside it, or a failed task;
    and where the task's next turn is refused the job's result because an earlier turn started it."""
    from ghost_agent.core import project_advancer as PA
    from ghost_agent.core.jobs import JobRegistry
    from ghost_agent.tools.delegate import tool_jobs
    from ghost_agent.tools.execute import _register_promoted_job
    from test_5az_autopilot import _attempts, _build, _mine, _model, _plan, _step
    from tests.test_4ul_autopilot_turns import _ctx
    monkeypatch.setenv("GHOST_PROJECT_TASK_TURNS", "1")
    store = ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")
    ctx = _ctx(store)
    ctx.sandbox_manager, ctx.job_registry = SimpleNamespace(), JobRegistry()
    monkeypatch.setattr(J, "get_job_supervisor", lambda _s: jobs)
    monkeypatch.setattr(jobs, "_computing", lambda pid: True)
    pid, (a, _b) = _plan(store, "Sum the timetable", "Write the page")
    go_on, turns, started, read = tmp_path / "go", [], [], []

    async def go(close, tools, kw):
        turns.append(_mine(store, pid))
        if len(turns) == 1:
            tok = request_id_context.set(kw["request_id"])
            try:
                cmd = f"sh -c 'while [ ! -e {go_on} ]; do sleep 0.1; done; echo 42' | tail"
                got = await asyncio.to_thread(jobs.run, cmd, timeout=1, exec_kwargs={"workdir": "/workspace", "demux": False})
                assert got[2], got[0].decode()[-300:]
                started.append(got[2])
                _register_promoted_job(ctx.job_registry, got[2], cmd)
            finally:
                request_id_context.reset(tok)
            return "It runs in the background; I go on when it ends."
        request_id_context.set(kw["request_id"])
        read.append(str(await tool_jobs(action="collect", job_id=started[0]["id"], context=ctx)))
        request_id_context.set("sub-ptask-another1-abc123")
        read.append(str(await tool_jobs(action="collect", job_id=started[0]["id"], context=ctx)))
        await _build(tools)
        await close(a, "DONE", "ok")
    _model(monkeypatch, store, go)
    await _step(ctx, pid)
    assert started[0]["id"] in str(store.recent_work_logs(pid, limit=1)[0])
    assert started[0]["quiet"] and store.get_task(a)["status"] == "PENDING"
    for _ in range(2):
        assert "background job" in (await _step(ctx, pid)).summary and turns == [a]
    go_on.write_text("")
    for _ in range(100):
        await asyncio.to_thread(jobs.reap)
        if not PA._task_job_running(ctx, a):
            break
        await asyncio.sleep(0.1)
    await _step(ctx, pid)
    assert turns == [a, a] and "42" in read[0] and "another request" in read[1] and store.get_task(a)["status"] == "DONE"
    assert await _attempts(store, pid, a) <= 1
