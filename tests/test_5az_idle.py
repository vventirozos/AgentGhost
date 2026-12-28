"""§5AZ: the idle cycle — a deferred call loses nothing, one failing item stops nothing, a clock step freezes
nothing, a binary file blocks no other, and a backup holds the hidden project files and says what it left out."""
import asyncio
import datetime
import json
import os
import shutil
import stat
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import dream as D
from ghost_agent.core import llm as L
from ghost_agent.core.agent import GhostAgent, GhostContext
from ghost_agent.memory import snapshot as S
from ghost_agent.memory.journal import MemoryJournal
from ghost_agent.memory.projects import ProjectStore

URL = "http://127.0.0.1:9"
SAID = ("My sister Elena is allergic to peanuts.", "My brother Markos lives in Patras.", "My dog is called Bruno.")


@pytest.fixture
def instant(monkeypatch):
    real = asyncio.sleep

    async def nap(_s, result=None):
        await real(0)
        return result
    monkeypatch.setattr(asyncio, "sleep", nap)


class Clock:
    """agent.py's `datetime`, moved by hand."""

    def __init__(self, monkeypatch):
        clock, real = self, datetime.datetime

        class _DT(real):
            @classmethod
            def now(cls, tz=None):
                return clock.t if tz is None else real.now(tz)
        self.t = _DT.combine(real.now().date(), real.now().time())     # its own type: agent.py asks isinstance
        mod = types.SimpleNamespace(**{k: getattr(datetime, k) for k in dir(datetime) if not k.startswith("__")})
        mod.datetime = _DT
        monkeypatch.setattr(A, "datetime", mod)

    def forward(self, **kw):
        self.t += datetime.timedelta(**kw)


def _put(journal, *texts):
    for t in texts:
        journal.append("smart_memory", {"text": f"USER: {t}\nAI: noted", "user": t, "model": "m"})


def _waiting(journal):
    return [i["data"]["user"] for i in journal._read_overflow() + journal.load()]


def _agent(tmp_path, answer):
    """A real agent, journal and LLM client whose worker pool IS the main server (production since §4ZR); only the
    wire is replaced. ``answer(request)`` returns a reply text or raises; ``posts`` collects the bodies."""
    posts = []

    def wire(req):
        if req.method == "POST" and b"messages" in req.content:
            posts.append(req.content.decode())
        out = answer(req)
        return out if isinstance(out, httpx.Response) else httpx.Response(
            200, json={"choices": [{"message": {"content": out}}]})
    client = L.LLMClient(URL, worker_nodes=[{"url": URL, "model": "m"}])
    for n in client.worker_clients:
        n["client"] = httpx.AsyncClient(transport=httpx.MockTransport(wire), base_url=URL)
    ctx = MagicMock(spec=GhostContext)
    ctx.args = SimpleNamespace(smart_memory=0.5, model="m", no_dream=False, autoadvance_idle=False, max_context=4000,
                               temperature=0.5, self_narrative_cooldown=86400, workspace_narrative_cooldown=21600)
    ctx.llm_client = client
    ctx.memory_system = MagicMock()
    ctx.memory_dir = tmp_path / "system" / "memory"
    ctx.memory_dir.mkdir(parents=True)
    for name in ("graph_memory", "profile_memory", "project_store", "workspace_model", "self_model",
                 "activity_log", "sandbox_dir", "last_real_activity_time", "last_owner_activity_time"):
        setattr(ctx, name, None)
    ctx.journal = MemoryJournal(ctx.memory_dir)
    ctx.last_activity_time = datetime.datetime.now() - datetime.timedelta(minutes=5)
    agent = GhostAgent(ctx)
    agent._bio_roll = lambda _p: True
    agent.posts = posts
    return agent


@pytest.fixture
def passes(monkeypatch):
    """The maintenance pass, counted instead of run."""
    ran = []

    async def dream(self, model_name=""):
        ran.append(1)
        self.last_dream_outcome = {"phase": "skipped", "side_output": True, "summary": "x"}
        return "x"
    monkeypatch.setattr(D.Dreamer, "dream", dream)
    return ran


# ── 1: a deferred call ───────────────────────────────────────────────────────

async def test_a_deferred_extraction_loses_no_memory_and_ends_the_drain(tmp_path, instant):
    """Fails where the deferral reads as a failed item: "the job will retry later", and the owner's sentence is
    gone (pending 0, model calls 0)."""
    a = _agent(tmp_path, lambda r: "{}")
    _put(a.context.journal, *SAID)
    a.context.llm_client._wait_for_foreground_clear = _defer_at(1)
    await a.process_journal_queue()
    assert _waiting(a.context.journal) == list(SAID)
    for item in a.context.journal._read_overflow():
        assert not {"retries", "node_down", "timeouts", "gate_retries"} & set(item)
    assert a.posts == []


def _defer_at(nth):
    """The client's wait for the foreground, giving up on its ``nth`` call as it does after 600 s."""
    n = {"i": 0}

    async def wait(label=""):
        n["i"] += 1
        if n["i"] >= nth:
            raise L.BackgroundDeferred(f"background call deferred: {label}")
    return wait


async def test_the_real_wait_behind_a_long_request_defers_and_keeps_the_item(tmp_path, instant):
    """The same through the client's own 600 s wait: a request that began while the item was being prepared."""
    a = _agent(tmp_path, lambda r: "{}")
    _put(a.context.journal, SAID[0])
    real = a.run_smart_memory_task

    async def begins(*args, **kw):
        a.context.llm_client.foreground_requests = 1
        return await real(*args, **kw)
    a.run_smart_memory_task = begins
    await a.process_journal_queue()
    assert _waiting(a.context.journal) == [SAID[0]] and a.posts == []


async def test_a_deferral_at_the_second_item_keeps_the_rest_in_order(tmp_path, instant):
    """Fails where the batch behind a deferred item is dropped or reordered."""
    a = _agent(tmp_path, lambda r: json.dumps({"score": 0.0, "fact": ""}))
    _put(a.context.journal, *SAID)
    a.context.llm_client._wait_for_foreground_clear = _defer_at(2)
    await a.process_journal_queue()
    assert _waiting(a.context.journal) == [SAID[1], SAID[2]]


@pytest.mark.parametrize("label", ["memory matter", "memory about"])
async def test_a_deferred_question_about_a_fact_sends_the_item_back(tmp_path, instant, label, monkeypatch):
    """Fails where a question that was never asked counts as answered: the fact was stored untagged, or a mere
    request was stored as a fact."""
    from ghost_agent.memory import attribution
    a = _agent(tmp_path, lambda r: json.dumps({"score": 0.9, "fact": "Elena, the user's sister, is allergic to peanuts"}))
    monkeypatch.setattr(attribution, "maybe_a_request", lambda _f: label == "memory about")
    a.context.memory_system.add.return_value = "ok"
    _put(a.context.journal, SAID[0])
    asked = []

    async def wait(task=""):
        asked.append(task)
        if task == label:
            raise L.BackgroundDeferred(f"background call deferred: {task}")
    a.context.llm_client._wait_for_foreground_clear = wait
    await a.process_journal_queue()
    assert label in asked, asked
    assert _waiting(a.context.journal) == [SAID[0]]
    a.context.memory_system.add.assert_not_called()


async def test_a_deferred_item_remembers_what_it_already_wrote(tmp_path, instant):
    """Fails where the graph write that landed before the deferral is applied again on the next reading."""
    from ghost_agent.memory.journal import ConsolidationDeferred
    a = _agent(tmp_path, lambda r: "{}")
    _put(a.context.journal, SAID[0])

    async def half(*args, committed=None, **kw):
        committed["graph"] = True
        raise ConsolidationDeferred("background call deferred: memory matter")
    a.run_smart_memory_task = half
    await a.process_journal_queue()
    assert [i.get("committed") for i in a.context.journal._read_overflow()] == [{"graph": True}]


async def test_a_deferred_lasting_question_is_not_a_yes(tmp_path):
    """Fails where "is home from the hospital" goes into the profile for good because nobody could be asked."""
    from ghost_agent.memory.journal import ConsolidationDeferred
    a = _agent(tmp_path, lambda r: "{}")
    a.context.profile_memory = MagicMock()
    a.context.profile_memory.is_on_demand.return_value = False
    a.context.llm_client._wait_for_foreground_clear = _defer_at(1)
    with pytest.raises(ConsolidationDeferred):
        await a._passing_values("family.mother", [("is home", "is home")], [], [], "USER: my mother is home", "m")


async def test_the_drain_pauses_for_a_scheduled_request_too(tmp_path, instant):
    """Fails where only the owner's activity clock pauses the drain: a scheduled request never moves it."""
    a = _agent(tmp_path, lambda r: json.dumps({"score": 0.0, "fact": ""}))
    _put(a.context.journal, *SAID)
    real = a.run_smart_memory_task

    async def one(*args, **kw):
        out = await real(*args, **kw)
        a.context.llm_client.foreground_requests = 1        # the scheduled turn starts after the first item
        return out
    a.run_smart_memory_task = one
    waits, wait = [], a.context.llm_client._wait_for_foreground_clear

    async def counted(label=""):
        waits.append(label)
        await wait(label)
    a.context.llm_client._wait_for_foreground_clear = counted
    await a.process_journal_queue()
    assert len(waits) == len(a.posts) == 1, "the second item waited its 600 s behind the request"
    assert _waiting(a.context.journal) == [SAID[1], SAID[2]]


def _workspace(tmp_path, critique):
    from ghost_agent.workspace import WorkspaceModel
    ws = WorkspaceModel(root=tmp_path / "system" / "workspace", enabled=True, narrative_critique_fn=critique)
    from ghost_agent.workspace.schema import WorkspaceEvent
    ws.activity.append(WorkspaceEvent(kind="command", summary="ran the tests of the ferry site"))
    return ws


def _diary(tmp_path, critique):
    from ghost_agent.selfhood import SelfModel
    from ghost_agent.selfhood.schema import Experience
    m = SelfModel(root=tmp_path / "system" / "selfhood", enabled=True, narrative_critique_fn=critique)
    m.autobio.append(Experience(summary="I helped Elena plan a ferry trip to Kos", tools_used=["web_search"]))
    return m


@pytest.mark.parametrize("fails", [L.BackgroundDeferred("background call deferred: narrative"),
                                   httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), None],
                         ids=["deferred", "down", "timeout", "empty"])
@pytest.mark.parametrize("which", ["workspace", "diary"])
async def test_a_narrative_the_model_did_not_write_keeps_the_text_and_is_tried_again_soon(
        tmp_path, monkeypatch, which, fails):
    """Fails where the raw template replaces the model's text, and the next try is 6 hours (a day for the diary)
    away."""
    monkeypatch.setenv("GHOST_SELFHOOD_NARRATIVE", "1")
    calls = []

    async def critique(_prompt):
        calls.append(1)
        if fails is None:
            return "  "
        raise fails
    a = _agent(tmp_path, lambda r: "{}")
    clock = Clock(monkeypatch)
    a.context.last_activity_time = clock.t - datetime.timedelta(minutes=20)
    a._last_dream_at = a._last_mirror_try_at = clock.t
    if which == "workspace":
        model = a.context.workspace_model = _workspace(tmp_path, critique)
    else:
        model = a.context.self_model = _diary(tmp_path, critique)
    model.narrative._persist("The model's own words about the ferry site.",
                             **({} if which == "workspace" else {"used_llm": True, "source_count": 1}))
    before = model.narrative.latest()
    await a._biological_tick()
    assert calls and model.narrative.latest() == before
    clock.forward(minutes=5)
    await a._biological_tick()
    assert len(calls) == 1, "tried again at once"
    clock.forward(minutes=6)
    await a._biological_tick()
    assert len(calls) == 2, "the whole cooldown was spent on a call that never ran"


@pytest.mark.parametrize("which", ["workspace", "diary"])
async def test_the_template_is_written_when_there_is_no_text_yet(tmp_path, monkeypatch, which):
    """Fails where a model that is down leaves no summary at all."""
    async def critique(_prompt):
        raise httpx.ConnectError("refused")
    model = (_workspace if which == "workspace" else _diary)(tmp_path, critique)
    assert await model.consolidate_narrative()
    assert ("ferry site" if which == "workspace" else "Elena") in model.narrative.latest()


# ── 2: an item that keeps failing ────────────────────────────────────────────

def _refuse(req):
    raise httpx.ConnectError("refused", request=req)


async def _night(a, clock, minutes):
    for _ in range(minutes):
        clock.forward(minutes=1)
        await a._biological_tick()


async def test_an_outage_stops_no_other_job_loses_no_item_and_is_not_hammered(tmp_path, instant, monkeypatch, passes):
    """Fails where phase 1 ends every tick: 300 minutes away gave 0 maintenance passes and 301 posts."""
    a = _agent(tmp_path, _refuse)
    clock = Clock(monkeypatch)
    _put(a.context.journal, SAID[0])
    await _night(a, clock, 600)
    assert len(passes) >= 5
    assert a._last_store_hygiene_at > datetime.datetime.min
    assert len(a.posts) <= 30
    assert _waiting(a.context.journal) == [SAID[0]]


async def test_a_new_item_ends_the_long_wait(tmp_path, instant, monkeypatch, passes):
    """Fails where a fact said after the worker came back waits half an hour behind an old failure."""
    up = {"v": False}
    a = _agent(tmp_path, lambda r: json.dumps({"score": 0.0, "fact": ""}) if up["v"] else _refuse(r))
    clock = Clock(monkeypatch)
    _put(a.context.journal, SAID[0])
    await _night(a, clock, 60)
    assert a._journal_wait_s() == 1800
    up["v"] = True
    _put(a.context.journal, SAID[1])
    await _night(a, clock, 2)
    assert _waiting(a.context.journal) == []
    assert a._journal_wait_s() == 60, "progress did not reset the wait"


async def test_a_lone_item_a_loaded_worker_times_out_on_is_never_dropped(tmp_path, instant, monkeypatch, passes):
    """Fails where the worker's other answers count against the item: with the short calls answered and the 90 s
    extraction timing out, a sound sentence was dropped after four hours."""
    def slow(req):
        raise httpx.ReadTimeout("slow", request=req)
    a = _agent(tmp_path, slow)
    clock = Clock(monkeypatch)
    _put(a.context.journal, SAID[0])
    for _ in range(40):
        a.context.llm_client.circuit_breaker.record_success(URL)
        await _night(a, clock, 31)
    assert _waiting(a.context.journal) == [SAID[0]]
    assert len(passes) >= 5 and len(a.posts) >= 20


@pytest.mark.parametrize("how", ["pause", "deferral"])
async def test_giving_way_to_a_request_does_not_lengthen_the_wait(tmp_path, instant, passes, how):
    """Fails where a paused or deferred drain counts as a fruitless one: two scheduled turns in a row and the next
    drain is half an hour away."""
    a = _agent(tmp_path, lambda r: "{}")
    _put(a.context.journal, SAID[0])
    if how == "deferral":
        a.context.llm_client._wait_for_foreground_clear = _defer_at(1)
    else:
        real = a.context.journal.pop_all

        def pop():
            a.context.llm_client.foreground_requests = 1
            return real()
        a.context.journal.pop_all = pop
    for _ in range(3):
        a._last_journal_at = datetime.datetime.min
        await a._biological_tick()
        a.context.llm_client.foreground_requests = 0
    assert _waiting(a.context.journal) == [SAID[0]] and a.posts == []
    assert a._journal_wait_s() == 60


async def test_an_item_that_arrives_during_a_failing_drain_ends_the_wait(tmp_path, instant, passes):
    """Fails where the drain counts it among what it left: a fact said meanwhile waited with the failed one."""
    a = _agent(tmp_path, _refuse)
    _put(a.context.journal, SAID[0])
    real = a.run_smart_memory_task

    async def one(*args, **kw):
        _put(a.context.journal, SAID[1])
        return await real(*args, **kw)
    a.run_smart_memory_task = one
    await a._biological_tick()
    assert _waiting(a.context.journal) == [SAID[0], SAID[1]]
    assert a._journal_wait_s() == 60
    a.run_smart_memory_task = real
    a._last_journal_at = datetime.datetime.min
    await a._biological_tick()
    assert a._journal_wait_s() > 60, "nothing new and nothing moved"


async def test_a_request_that_came_during_a_fruitless_drain_ends_the_tick(tmp_path, instant, passes):
    """Fails where the later jobs start on top of a live request."""
    a = _agent(tmp_path, _refuse)
    a.context.last_activity_time = datetime.datetime.now() - datetime.timedelta(minutes=20)
    _put(a.context.journal, SAID[0])
    real = a.process_journal_queue

    async def drain():
        await real()
        a.context.llm_client.foreground_requests = 1
    a.process_journal_queue = drain
    await a._biological_tick()
    assert passes == []


async def test_a_drain_that_raises_stops_no_other_job(tmp_path, passes):
    """Fails where an unreadable journal file ends every tick with an error."""
    a = _agent(tmp_path, _refuse)
    a.context.last_activity_time = datetime.datetime.now() - datetime.timedelta(minutes=20)
    _put(a.context.journal, SAID[0])

    async def boom():
        raise OSError("I/O error")
    a.process_journal_queue = boom
    await a._biological_tick()
    assert passes == [1]
    assert a._journal_wait_s() == 300, "an unreadable file is not retried every minute"


# ── 1 and 3: the maintenance pass ────────────────────────────────────────────

def _projects(tmp_path, **projects):
    """``name={file: bytes}``; the last named is the most recently updated."""
    sandbox = tmp_path / "sandbox"
    memory = tmp_path / "system" / "memory"
    memory.mkdir(parents=True, exist_ok=True)
    store = ProjectStore(memory, sandbox_root=sandbox)
    ids = {}
    for name, files in projects.items():
        p = store.create_project(name)
        pid = ids[name] = p["id"] if isinstance(p, dict) else p
        t = store.add_task(pid, "build it")
        folder = sandbox / "projects" / pid
        folder.mkdir(parents=True, exist_ok=True)
        for rel, data in files.items():
            (folder / rel).write_bytes(data)
            store.register_file_artifact(t["id"] if isinstance(t, dict) else t, rel)
    return store, ids


def _dreamer(ctx):
    return D.Dreamer(ctx)


def _ctx(tmp_path, store, chat, **kw):
    return SimpleNamespace(memory_system=SimpleNamespace(collection=1), project_store=store,
                           llm_client=SimpleNamespace(chat_completion=chat),
                           memory_dir=tmp_path / "system" / "memory", **kw)


async def test_binary_deliverables_do_not_take_every_place(tmp_path, monkeypatch):
    """Fails where four pictures without a description fill the pass's four places every time: no page and no other
    project was ever described. And a picture is read once, not on every pass."""
    png = {f"p{i}.png": b"\x89PNG\x00\x00" for i in range(6)}
    store, ids = _projects(tmp_path, old={"readme.py": b"print('hello')"}, album={**png, "index.html": b"<h1>x</h1>"})

    async def chat(payload, **kw):
        return {"choices": [{"message": {"content": json.dumps({"descriptions": ["a page of the site"] * 4})}}]}
    from ghost_agent.utils import host_paths
    reads = []
    real = host_paths.read_agent_path
    monkeypatch.setattr(host_paths, "read_agent_path", lambda p, *a, **k: reads.append(str(p)) or real(p, *a, **k))
    ctx = _ctx(tmp_path, store, chat)
    for _ in range(3):
        await _dreamer(ctx)._backfill_file_manifests("m")
    assert set(store.get_file_manifest(ids["album"])) == {"index.html"}
    assert set(store.get_file_manifest(ids["old"])) == {"readme.py"}
    assert sum(r.endswith(".png") for r in reads) == 6


async def test_files_the_model_gives_no_line_for_go_to_the_back(tmp_path):
    """Fails where four files without a usable line are asked about on every pass and the fifth never."""
    store, ids = _projects(tmp_path, site={f"f{i}.txt": b"text" for i in range(5)})
    asked = []

    async def chat(payload, **kw):
        body = payload["messages"][1]["content"]
        asked.append(body)
        good = "f4.txt" in body
        return {"choices": [{"message": {"content": json.dumps({"descriptions": ["the fifth file"] if good else [""] * 4})}}]}
    ctx = _ctx(tmp_path, store, chat)
    for _ in range(4):
        await _dreamer(ctx)._backfill_file_manifests("m")
    assert set(store.get_file_manifest(ids["site"])) == {"f4.txt"}
    assert sum("f0.txt" in b for b in asked) == 2, "the four are never asked about again"


async def test_a_deferred_maintenance_call_costs_no_cooldown(tmp_path, monkeypatch):
    """Fails where a pass whose model calls were deferred waits its full 30-120 min, and the merges 6 hours."""
    graph = MagicMock()
    graph.propose_merge_candidates.return_value = [{"old_node": "ferry", "new_node": "ferrys", "kind": "fuzzy"}]
    graph.prune_stale_edges.return_value = 0
    monkeypatch.setenv("GHOST_SNAPSHOTS", "0")
    a = _agent(tmp_path, lambda r: "{}")
    a.context.graph_memory = graph
    a.context._last_store_maintenance = 0
    clock = Clock(monkeypatch)
    a.context.last_activity_time = clock.t - datetime.timedelta(minutes=11)
    calls = []

    async def chat(payload, **kw):
        calls.append(kw.get("task_label"))
        raise L.BackgroundDeferred("background call deferred: dream")
    a.context.llm_client.chat_completion = chat
    await a._biological_tick()
    assert calls == ["dream"]
    clock.forward(minutes=11)
    await a._biological_tick()
    assert calls == ["dream", "dream"]


# ── 4: the backup ────────────────────────────────────────────────────────────

async def test_a_deferred_file_description_marks_the_pass(tmp_path, monkeypatch):
    """Fails where the pass reads as an ordinary empty one, so the next is 60 min away and later still; and where
    the file loses its turn."""
    monkeypatch.setenv("GHOST_SNAPSHOTS", "0")
    store, ids = _projects(tmp_path, site={"index.html": b"<h1>x</h1>"})
    up = {"v": False}

    async def chat(payload, **kw):
        if not up["v"]:
            raise L.BackgroundDeferred("background call deferred: manifest-backfill")
        return {"choices": [{"message": {"content": json.dumps({"descriptions": ["a page of the site"]})}}]}
    ctx = _ctx(tmp_path, store, chat)
    d = _dreamer(ctx)
    await d.dream("m")
    assert d.last_dream_outcome["deferred"] is True
    up["v"] = True
    await _dreamer(ctx)._backfill_file_manifests("m")
    assert set(store.get_file_manifest(ids["site"])) == {"index.html"}


async def test_one_pass_opens_a_bounded_number_of_files_and_goes_on_from_there(tmp_path, monkeypatch):
    """Fails where a folder of a thousand pictures is read in one pass."""
    monkeypatch.setattr(D.Dreamer, "MANIFEST_READS_PER_PASS", 5)
    from ghost_agent.utils import host_paths
    reads = []
    real = host_paths.read_agent_path
    monkeypatch.setattr(host_paths, "read_agent_path", lambda p, *a, **k: reads.append(str(p)) or real(p, *a, **k))
    store, ids = _projects(tmp_path, album={**{f"p{i}.png": b"\x00" for i in range(12)}, "z.txt": b"text"})

    async def chat(payload, **kw):
        return {"choices": [{"message": {"content": json.dumps({"descriptions": ["the notes of the album"]})}}]}
    ctx, per_pass = _ctx(tmp_path, store, chat), []
    for _ in range(3):
        before = len(reads)
        await _dreamer(ctx)._backfill_file_manifests("m")
        per_pass.append(len(reads) - before)
    assert per_pass == [5, 5, 3]
    assert set(store.get_file_manifest(ids["album"])) == {"z.txt"}


def _home(tmp_path):
    memory = tmp_path / "system" / "memory"
    memory.mkdir(parents=True)
    (memory / "user_profile.json").write_text(json.dumps({"root": {"name": "Elena"}}))
    p = tmp_path / "sandbox" / "projects" / "abc"
    (p / ".git" / "objects").mkdir(parents=True)
    (p / ".git" / "HEAD").write_text("ref: refs/heads/main")
    (p / ".git" / "objects" / "ab12").write_bytes(b"blob")
    os.chmod(p / ".git" / "objects" / "ab12", 0o444)
    (p / ".env").write_text("TOKEN=example")
    (p / "index.html").write_text("x")
    (p / "run.sh").write_text("#!/bin/sh")
    os.chmod(p / "run.sh", 0o755)
    for cache in (".cache", "node_modules", ".browser_profile"):
        (p / cache).mkdir()
        (p / cache / "c").write_text("c")
    return p


def test_a_backup_brings_hidden_project_files_back(tmp_path):
    """Fails where every name starting with a dot is left out: a restored project had no history and no .env."""
    p = _home(tmp_path)
    res = S.take_snapshot(tmp_path)
    assert res["ok"], res
    shutil.rmtree(p)
    shutil.copytree(Path(res["path"]) / "sandbox" / "projects" / "abc", p)       # the documented restore, by hand
    assert (p / ".env").read_text() == "TOKEN=example"
    assert (p / ".git" / "HEAD").exists() and (p / ".git" / "objects" / "ab12").read_bytes() == b"blob"
    assert os.access(p / "run.sh", os.X_OK)
    assert not [c for c in (".cache", "node_modules", ".browser_profile") if (p / c).exists()]


def test_a_backup_names_what_it_left_out(tmp_path, monkeypatch):
    """Fails where an unreadable file and one over the size limit are missing from a "verified" backup without a
    word."""
    p = _home(tmp_path)
    monkeypatch.setattr(S, "SANDBOX_FILE_MAX", 100)
    (p / "film: part 1.bin").write_bytes(b"x" * 200)
    (p / "a: locked.txt").write_text("secret")
    os.chmod(p / "a: locked.txt", 0)
    res = S.take_snapshot(tmp_path)
    man = json.loads((Path(res["path"]) / "MANIFEST.json").read_text())
    why = {r["path"]: r["reason"] for r in man["skipped"]}
    assert set(why) == {"sandbox/projects/abc/film: part 1.bin", "sandbox/projects/abc/a: locked.txt"}
    assert "limit" in why["sandbox/projects/abc/film: part 1.bin"]
    assert "PermissionError" in why["sandbox/projects/abc/a: locked.txt"]
    assert res["skipped"] == man["skipped_count"] == 2
    assert "sandbox/projects/abc/.cache" in man["caches_left_out"] and man["caches_left_out_count"] == 3


def test_the_list_of_left_out_paths_is_bounded_and_its_count_whole(tmp_path, monkeypatch):
    """Fails where a folder of ten thousand links fills the manifest."""
    p = _home(tmp_path)
    monkeypatch.setattr(S, "SKIPPED_LISTED", 3)
    for i in range(8):
        os.symlink("/etc/hosts", p / f"l{i}")
    man = json.loads((Path(S.take_snapshot(tmp_path)["path"]) / "MANIFEST.json").read_text())
    assert len(man["skipped"]) == 3 and man["skipped_count"] == 8


def test_a_backup_is_closed_to_other_accounts(tmp_path):
    """Fails where the copy of a project's .env is readable by every account of the machine."""
    _home(tmp_path)
    backups = tmp_path / "system" / "backups"
    backups.mkdir(mode=0o755)
    snap = Path(S.take_snapshot(tmp_path)["path"])
    for q in (backups, snap, *snap.rglob("*")):
        assert not stat.S_IMODE(q.lstat().st_mode) & 0o077, q


def test_a_folder_named_by_the_operator_keeps_its_mode(tmp_path):
    """Fails where `--dest` closes a shared folder that is not the agent's; the backup in it is closed."""
    _home(tmp_path)
    dest = tmp_path / "shared"
    dest.mkdir()
    os.chmod(dest, 0o755)
    snap = Path(S.take_snapshot(tmp_path, dest)["path"])
    assert stat.S_IMODE(dest.stat().st_mode) == 0o755 and stat.S_IMODE(snap.stat().st_mode) == 0o700


def test_an_older_backup_still_restores_and_rotates(tmp_path):
    """Fails where a backup made before §5AZ (open modes, no skip fields in its manifest) is refused or never
    pruned."""
    _home(tmp_path)
    first = Path(S.take_snapshot(tmp_path)["path"])
    old = first.with_name("20260101T000000Z-auto")
    first.rename(old)
    man = json.loads((old / "MANIFEST.json").read_text())
    for k in ("skipped", "skipped_count", "caches_left_out", "caches_left_out_count"):
        man.pop(k)
    (old / "MANIFEST.json").write_text(json.dumps(man))
    for q in (old, *old.rglob("*")):
        os.chmod(q, 0o755 if q.is_dir() else 0o644)
    (tmp_path / "system" / "memory" / "user_profile.json").write_text("{}")
    res = S.restore_memory(tmp_path, old)
    assert res["ok"], res
    assert "Elena" in (tmp_path / "system" / "memory" / "user_profile.json").read_text()
    assert S.take_snapshot(tmp_path, keep=1)["pruned"] == [old.name]


def _deep(at, levels, width):
    """Folders nested past the 1024 bytes a path may have, a file in each; made by handle, as a program can."""
    fd = os.open(at, os.O_RDONLY)
    for _ in range(levels):
        os.mkdir("d" * width, dir_fd=fd)
        inner = os.open("d" * width, os.O_RDONLY, dir_fd=fd)
        os.close(fd)
        fd = inner
        os.close(os.open("f.db", os.O_CREAT | os.O_WRONLY, 0o644, dir_fd=fd))
    os.fchmod(fd, 0o555)
    os.close(fd)


@pytest.mark.parametrize("levels,width", [(30, 40), (6, 200), (80, 30)])
def test_a_path_too_long_to_name_fails_no_backup(tmp_path, levels, width):
    """Fails where one path over 1024 bytes in a project ends every backup of the stores, is left open, or cannot
    be removed with its old backup."""
    p = _home(tmp_path)
    _deep(p, levels, width)
    res = S.take_snapshot(tmp_path)
    assert res["ok"], res
    snap = Path(res["path"])
    seen = 0
    for _base, dirs, names, fd in os.fwalk(snap):
        for n in dirs + names:
            assert not os.stat(n, dir_fd=fd, follow_symlinks=False).st_mode & 0o077
        seen += "f.db" in names
    listed = sum(f["path"].endswith("/f.db") for f in json.loads((snap / "MANIFEST.json").read_text())["files"])
    assert seen == listed == min(levels, 64 - 2)
    assert S.prune_snapshots(snap.parent, keep=0) == [snap.name] and not snap.exists()


def test_project_files_that_cannot_be_copied_do_not_cost_the_stores(tmp_path, monkeypatch):
    """Fails where any error in the project copy ends the backup; a full disk still does."""
    from ghost_agent.tools import file_system as F
    _home(tmp_path)

    def broken(code):
        def copy(*_a, **_k):
            raise OSError(code, os.strerror(code))
        return copy
    monkeypatch.setattr(F, "copytree_nofollow", broken(5))
    res = S.take_snapshot(tmp_path)
    assert res["ok"] and res["skipped"] == 1
    assert (Path(res["path"]) / "memory" / "user_profile.json").exists()
    monkeypatch.setattr(F, "copytree_nofollow", broken(28))
    assert not S.take_snapshot(tmp_path)["ok"]


def test_a_folder_that_cannot_be_listed_costs_only_itself(tmp_path, monkeypatch):
    """Fails where a read error in one folder ends the copy of every project behind it."""
    p = _home(tmp_path)
    (p / "aa_bad").mkdir()
    bad = os.stat(p / "aa_bad").st_ino
    real = os.listdir

    def listdir(at="."):
        if isinstance(at, int) and os.fstat(at).st_ino == bad:
            raise OSError(5, "Input/output error")
        return real(at)
    monkeypatch.setattr(os, "listdir", listdir)
    res = S.take_snapshot(tmp_path)
    assert res["ok"] and res["skipped"] == 1
    assert (Path(res["path"]) / "sandbox/projects/abc/index.html").exists()


def test_a_store_that_cannot_be_closed_fails_and_a_project_file_does_not(tmp_path, monkeypatch):
    """Fails where the two are treated alike."""
    _home(tmp_path)
    real = os.chmod
    bad = {"name": "index.html"}

    def chmod(path, mode, **kw):
        if "dir_fd" in kw and path == bad["name"]:
            raise PermissionError(1, "no")
        return real(path, mode, **kw)
    monkeypatch.setattr(os, "chmod", chmod)
    for f in (tmp_path / "sandbox/projects/abc/index.html", tmp_path / "system/memory/user_profile.json"):
        real(f, 0o644)
    res = S.take_snapshot(tmp_path)
    assert res["ok"] and res["skipped"] == 1
    bad["name"] = "user_profile.json"
    assert not S.take_snapshot(tmp_path)["ok"]


def test_a_backup_that_runs_out_of_time_leaves_nothing(tmp_path, monkeypatch):
    """Fails where the stopped copy's folder stays for good: one more on every idle pass until the disk is full."""
    _home(tmp_path)
    real, seen = S.json.loads, []

    def loads(text, *a, **k):
        row = real(text, *a, **k)
        if isinstance(row, dict) and "part" in row:
            seen.append(os.path.isdir(row["part"]))
            os.kill(child["p"].pid, 19 if os.uname().sysname == "Linux" else 17)       # SIGSTOP: it hangs from here
        return row
    import subprocess
    child, popen = {}, subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: child.setdefault("p", popen(*a, **k)))
    monkeypatch.setattr(S.json, "loads", loads)
    res = S.take_snapshot_isolated(tmp_path, timeout_s=6)
    assert seen == [True]
    assert not res["ok"] and "not finished after 6 s" in res["problems"][0]
    assert list((tmp_path / "system" / "backups").iterdir()) == []


def test_the_vector_lock_is_let_go_before_the_project_files_are_copied(tmp_path, monkeypatch):
    """Fails where the agent's memory writes wait for the whole project copy, or are free while the stores are read."""
    _home(tmp_path)
    log = []

    class Lock:
        def __enter__(self):
            log.append("held")

        def __exit__(self, *_a):
            log.append("free")
    real = S.json.loads

    def loads(text, *a, **k):
        row = real(text, *a, **k)
        if isinstance(row, dict):
            log.extend(k for k in ("part", "stores_copied", "ok") if k in row)
        return row
    monkeypatch.setattr(S.json, "loads", loads)
    res = S.take_snapshot_isolated(tmp_path, hold=Lock())
    assert res["ok"], res
    assert log == ["held", "part", "stores_copied", "free", "ok"]


def test_the_stores_are_copied_before_the_child_says_so(tmp_path):
    """Fails where the lock is let go while a store is still to be copied, or only after the project files."""
    _home(tmp_path)
    part, there = {}, []

    def say(row):
        part.update(row)
        if "stores_copied" in row:
            there.extend(p.name for p in Path(part["part"]).iterdir())
    assert S.take_snapshot(tmp_path, say=say)["ok"]
    assert there == ["memory"]


def test_a_copy_nobody_writes_is_swept_before_the_next_and_a_live_one_is_not(tmp_path, monkeypatch):
    """Fails where only a published backup sweeps (a copy that never finishes leaves one more each time), or where
    the folder another process is writing is taken away."""
    _home(tmp_path)
    root = tmp_path / "system" / "backups"
    dead, live, young = (root / f"2026010{i}T000000Z-auto.partial" for i in (1, 2, 3))
    for d in (dead, live, young):
        (d / "memory").mkdir(parents=True)
    old = datetime.datetime.now().timestamp() - 3 * 86400
    for d in (dead, live):
        os.utime(d, (old, old))
    fd = S._lock_partial(live)
    monkeypatch.setattr(S, "verify_snapshot", lambda _p: ["chroma: broken"])        # this one is not published either
    try:
        assert not S.take_snapshot(tmp_path)["ok"]
        assert sorted(root.iterdir()) == [live, young]
    finally:
        os.close(fd)
    assert S.sweep_partials(root) == [live.name]


def test_a_copy_being_written_is_locked(tmp_path, monkeypatch):
    """Fails where the writer never takes the lock the sweep asks for."""
    _home(tmp_path)
    asked = []

    def verify(part):
        old = datetime.datetime.now().timestamp() - 3 * 86400
        os.utime(part, (old, old))
        asked.append(S.sweep_partials(part.parent))
        return []
    monkeypatch.setattr(S, "verify_snapshot", verify)
    assert S.take_snapshot(tmp_path)["ok"]
    assert asked == [[]]


async def test_too_little_disk_space_refuses_the_copy_and_says_so_once(tmp_path, monkeypatch):
    """Fails where the disk is filled first, or the refusal is repeated on every idle pass."""
    _home(tmp_path)
    (tmp_path / "system" / "notes.jsonl").write_bytes(b"x" * 5000)
    free = {"n": 4000}
    monkeypatch.setattr(S.shutil, "disk_usage", lambda _p: SimpleNamespace(free=free["n"]))
    monkeypatch.setattr(D, "_SNAPSHOT_REFUSAL", {})
    lines = []
    monkeypatch.setattr(D, "pretty_log", lambda *a, **k: lines.append(" ".join(map(str, a))))
    d = D.Dreamer(SimpleNamespace(memory_system=None, memory_dir=tmp_path / "system" / "memory"))
    assert await d._maybe_snapshot() == "store snapshot FAILED"
    assert "not enough free disk space" in lines[0]
    with monkeypatch.context() as m:
        m.setattr(S, "_bytes_of_stores", lambda _home: 9 * 10 ** 9)
        for n in (31 * 10 ** 8, 34 * 10 ** 8):          # other numbers, the same refusal
            free["n"] = n
            assert await d._maybe_snapshot() == "store snapshot FAILED"
    assert len(lines) == 1
    free["n"] = 4000
    backups = tmp_path / "system" / "backups"
    assert not backups.exists()
    # what a killed copy left is removed first: it may be what fills the disk
    left = backups / "20260101T000000Z-auto.partial"
    left.mkdir(parents=True)
    old = datetime.datetime.now().timestamp() - 3 * 86400
    os.utime(left, (old, old))
    assert await d._maybe_snapshot() == "store snapshot FAILED" and not left.exists()
    free["n"] = 10 ** 9
    assert (await d._maybe_snapshot()).startswith("snapshot ")


async def test_the_log_line_says_how_many_paths_are_missing(tmp_path, monkeypatch):
    """Fails where the operator reads "verified" and nothing about the missing file."""
    p = _home(tmp_path)
    os.symlink("/etc/hosts", p / "hosts")
    lines = []
    monkeypatch.setattr(D, "pretty_log", lambda *a, **k: lines.append(" ".join(map(str, a))))
    d = D.Dreamer(SimpleNamespace(memory_system=None, memory_dir=tmp_path / "system" / "memory"))
    assert (await d._maybe_snapshot()).startswith("snapshot ")
    assert any("1 project path(s) NOT in it" in ln for ln in lines), lines


# ── 5: the clock ─────────────────────────────────────────────────────────────

async def test_a_corrected_clock_does_not_hold_the_idle_jobs(tmp_path, monkeypatch, passes):
    """Fails where a request stamped one day ahead, or a job's own stamp, stops the job for a day (first pass after
    1,450 minutes)."""
    a = _agent(tmp_path, _refuse)
    clock = Clock(monkeypatch)
    ahead = clock.t + datetime.timedelta(days=1)
    a.context.last_activity_time = a.context.last_real_activity_time = ahead
    a._last_dream_at = a._last_store_hygiene_at = a._idle_window_at = ahead
    await _night(a, clock, 45)
    assert passes and a._last_store_hygiene_at < ahead
    assert a.context.last_real_activity_time < ahead


async def test_a_backup_stamped_ahead_of_the_clock_does_not_stop_the_daily_one(tmp_path):
    """Fails where the newest backup carries tomorrow's time: none was taken until then. And one good one is enough:
    the next pass takes no other."""
    _home(tmp_path)
    snap = Path(S.take_snapshot(tmp_path)["path"])
    ahead = snap.with_name("20990101T000000Z-auto")
    snap.rename(ahead)
    later = datetime.datetime.now().timestamp() + 10 * 86400
    os.utime(ahead, (later, later))
    d = D.Dreamer(SimpleNamespace(memory_system=None, memory_dir=tmp_path / "system" / "memory"))
    assert (await d._maybe_snapshot()).startswith("snapshot ")
    assert await d._maybe_snapshot() == ""


def test_store_maintenance_stamped_ahead_is_due():
    """Fails where the 6-hourly store maintenance waits out a clock correction."""
    import time
    ctx = SimpleNamespace(memory_system=None, _last_store_maintenance=time.time() + 86400)
    assert D.Dreamer(ctx)._maintenance_due()
    ctx._last_store_maintenance = time.time() - 60
    assert not D.Dreamer(ctx)._maintenance_due()


def test_project_files_that_do_not_fit_do_not_cost_the_stores_their_backup(tmp_path, monkeypatch):
    """Fails where the size of the project files refuses the whole backup, or their absence is not said."""
    p = _home(tmp_path)
    (p / "data.bin").write_bytes(b"x" * 5_000_000)
    room = S._bytes_of_stores(tmp_path) + 1000
    monkeypatch.setattr(S.shutil, "disk_usage", lambda _p: SimpleNamespace(free=room))
    r = S.take_snapshot(tmp_path)
    assert r["ok"] and r["skipped"] == 1
    out = Path(r["path"])
    assert not (out / "sandbox").exists()
    m = json.loads((out / "MANIFEST.json").read_text())
    assert m["skipped"] == [{"path": "sandbox", "reason": "not enough free disk space for the project files"}]
    assert m["files"]
