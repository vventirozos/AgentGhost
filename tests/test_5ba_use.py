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
import sqlite3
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

            def nth(src, dst, lift=True):
                n.append(src)
                if len(n) == when:
                    raise KeyboardInterrupt
                return move(src, dst, lift)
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

    def dies(src, dst, lift=True):
        n.append(src)
        if len(n) == 4:
            raise KeyboardInterrupt
        return real(src, dst, lift)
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


def test_the_start_of_the_agent_deletes_what_is_over(home, monkeypatch):
    """Fails where nothing calls the purge."""
    h = home.path
    _erase(h)
    cid = EC.copies(h)[0]["id"]
    m = json.loads((h / EC.FOLDER / cid / EC.MANIFEST).read_text())
    (h / EC.FOLDER / cid / EC.MANIFEST).write_text(json.dumps(dict(m, expires=time.time() - 1)))

    async def boot():
        assert EC.start_purging(SimpleNamespace(memory_dir=h / "system/memory", activity_log=None))
        await asyncio.sleep(0.3)
    asyncio.run(boot())
    assert not list((h / EC.FOLDER).iterdir())


def test_a_copy_without_its_manifest_still_ends(home):
    """Fails where an unreadable manifest keeps erased data for ever."""
    h = home.path
    _erase(h)
    cid = EC.copies(h)[0]["id"]
    (h / EC.FOLDER / cid / EC.MANIFEST).write_text("{torn")
    assert [m["id"] for m in EC.copies(h)] == [cid]
    assert EC.purge(h, time.time() + EC.KEEP_S + 60) == [] and not list((h / EC.FOLDER).iterdir())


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


def test_what_cannot_be_moved_is_still_erased_and_named(home, monkeypatch):
    """Fails where a file the copy cannot take stays in use, or its loss is not told."""
    h, real = home.path, EC.move

    def refuses(src, dst, lift=True):
        if src.name == "user_profile.json":
            raise OSError(28, "No space left on device")
        return real(src, dst, lift)
    monkeypatch.setattr(EC, "move", refuses)
    rep = _erase(h)
    assert not (h / "system/memory/user_profile.json").exists()
    assert rep["not_kept"] == ["system/memory/user_profile.json"] and "user_profile.json" in EA.summary(rep)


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
    """``looks(n, takes, per_round)``: n pictures sent at once to a node that reads 3 at a time; the time scale is 1/200."""
    from PIL import Image

    def run(n, takes, per_round, bound=None):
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

        async def go():
            return await asyncio.gather(*(V.tool_vision_analysis(action="describe_picture", target=x, llm_client=client,
                                                                 sandbox_dir=tmp_path) for x in names))
        return names, asyncio.run(go()), node
    return run


def test_every_picture_of_a_large_batch_is_read(looks):
    """Fails where the wait is the same for the first and the seventeenth: the last six were dropped after 90 s."""
    _names, out, node = looks(17, 0.1, 0.25)
    assert ["a red boat" in o for o in out] == [True] * 17 and node.peak == 3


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
    assert L.queue_wait_s(90, 0, 3) == 90 and L.queue_wait_s(90, 14, 3) == 450 and L.queue_wait_s(90, 900, 3) == 780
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
    import shutil
    app = _agent_app(tmp_path)[0] if which == "agent" else iface.app
    key = "table-test-key" if which == "agent" else iface.GHOST_API_KEY
    head = {"X-Ghost-Key": key, "content-type": "multipart/form-data; boundary=B"}
    c = TestClient(app, raise_server_exceptions=False)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=10 ** 12, used=0, free=1200 * 1024 * 1024))
    r = c.post("/api/upload", content=b"", headers={**head, "content-length": str(600 * 1024 * 1024)})
    assert r.status_code == 507 and "free disk space" in r.text
    r = c.post("/api/upload", files={"file": ("a.txt", b"hello")}, headers={"X-Ghost-Key": key})
    assert r.status_code != 507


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
