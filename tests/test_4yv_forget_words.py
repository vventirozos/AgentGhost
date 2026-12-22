"""§4YV: a forget removed the facts and left the owner's words: the diary kept the message ("how are you" and recall
read it), a message still waiting in the queue became a fact afterwards, and the diary wrote down the forget request.
Every person, place and event here is invented."""
import asyncio
import datetime as dt
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.journal import MemoryJournal
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.vector import VectorMemory
from ghost_agent.selfhood import sentiment as SE
from ghost_agent.selfhood.autobiographical import FORGOTTEN_SUMMARY
from ghost_agent.selfhood.model import SelfModel
from ghost_agent.tools import forget_said as F
from ghost_agent.tools import memory as M
from ghost_agent.tools.introspect import tool_introspect
from ghost_agent.utils.logging import request_id_context

NEWS = "i have to go to volos to visit my cousin, he's in the clinic, recovering slowly"
FACT = "The user has to visit their cousin, who is in the clinic in Volos."
OTHER = "my bike needs a new chain"


@pytest.fixture
def w(tmp_path):
    """The owner's stores, with one message on the news and one on something else."""
    sm = SelfModel(root=tmp_path / "selfhood")
    w = SimpleNamespace(sm=sm, vm=VectorMemory(tmp_path / "v", "http://x"), pm=ProfileMemory(tmp_path),
                        gm=GraphMemory(tmp_path), journal=MemoryJournal(tmp_path), sessions=None, pad=None, root=tmp_path)
    clock = [dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)]

    def said(text, reply="ok"):
        """One turn, a minute after the one before."""
        clock[0] += dt.timedelta(minutes=1)
        exp = sm.capture_turn(trajectory_id="t", user_request=text, tool_names=[], outcome="unknown",
                              final_response=reply)
        lines = sm.autobio.path.read_text().rstrip("\n").split("\n")
        exp.timestamp = clock[0].isoformat()
        lines[-1] = json.dumps({**json.loads(lines[-1]), "timestamp": exp.timestamp}, ensure_ascii=False)
        sm.autobio.path.write_text("\n".join(lines) + "\n")
        return exp
    w.said = said
    return w


def _forget(w, target, rid="req-1", **kw):
    async def go():
        return await M.tool_knowledge_base(
            action="forget", target=target, sandbox_dir=w.root, memory_system=w.vm, profile_memory=w.pm,
            graph_memory=w.gm, self_model=w.sm, journal=w.journal, session_store=w.sessions,
            scratchpad=w.pad, **kw)
    token = request_id_context.set(rid)
    try:
        return str(asyncio.run(go()))
    finally:
        request_id_context.reset(token)


def _diary(w):
    return w.sm.autobio.path.read_text()


def test_the_message_a_forgotten_fact_came_from_goes_with_it(w):
    exp = w.said(NEWS, "I'm sorry about your cousin.")
    w.said(OTHER, "Which bike is it?")
    w.vm.add(FACT, {"type": "auto", "timestamp": exp.timestamp})
    out = _forget(w, "cousin in clinic")
    assert "✅ Diary: removed the words of 1 message(s), each as a whole." in out
    text = _diary(w)
    assert "clinic" not in text and "volos" not in text and "cousin" not in text
    assert OTHER in text and "Which bike" in text
    row = list(w.sm.autobio.iter_experiences())[0]                      # the row stays: when, tools, outcome
    assert (row.id, row.timestamp, row.outcome) == (exp.id, exp.timestamp, "unknown")
    assert row.summary == FORGOTTEN_SUMMARY


@pytest.mark.parametrize("target,gone", [
    ("cousin in the clinic", True), ("cousin", True), ("Volos", True), ("cousin's clinic", True),
    ("cousin wedding", False), ("bikes shed", False), ("Kosmas", False),
])
def test_news_that_never_became_a_fact_is_forgotten_too(w, target, gone):
    w.said(NEWS)
    out = _forget(w, target)
    assert ("clinic" not in _diary(w)) is gone
    assert ("done (no stored fact matched it)" in out) is gone


def test_a_message_that_says_only_a_part_is_kept_and_shown(w):
    w.said(NEWS)
    out = _forget(w, "cousin's illness")
    assert "clinic" in _diary(w) and "✅" not in out
    assert "1 message(s) name only a part" in out and 'visit my cousin' in out


def test_recall_and_the_overview_no_longer_say_it(w):
    for text in (OTHER, NEWS, "what is the weather"):
        w.said(text)
    ctx = SimpleNamespace(memory_dir=None, args=None, activity_log=None, profile_memory=w.pm, self_model=w.sm)

    def look(**kw):
        return asyncio.run(tool_introspect(self_model=w.sm, context=ctx, **kw))
    assert "cousin" in look(action="recall", query="cousin clinic volos") and "cousin" in look(action="overview")
    _forget(w, "cousin")
    for kw in ({"action": "recall", "query": "cousin clinic volos"}, {"action": "overview"}, {"action": "recent"}):
        out = look(**kw).replace("'cousin clinic volos'", "")           # the search repeats its own words
        assert "clinic" not in out and "visit my" not in out
        assert FORGOTTEN_SUMMARY not in out or kw["action"] == "recall"
    assert OTHER in look(action="overview")


def _kept_then_removed(w, target, words, why):
    """Shown with the reason and the call that removes them; that call removes them."""
    out = _forget(w, target)
    assert words in _diary(w) and why in out and "items='said'" in out and "✅ Diary" not in out, out
    out = _forget(w, target, items="said")
    assert words not in _diary(w) and "✅ Diary: removed the words" in out


def test_a_name_the_profile_still_holds_is_shown_first(w):
    w.pm.update("work", "office", "a small office in Volos")
    w.said("volos is windy today")
    m = F.Matcher("Volos", [], w.pm)
    assert m.why_ask == "the profile still holds that name"
    w.pm.update("root", "name", "Elena")
    assert not F.Matcher("Elena", [], w.pm)                          # the owner's own name is no topic


def test_what_was_said_about_a_file_is_shown_first(w):
    w.said("fix the makefile so the tests run on arm")
    (w.root / "Makefile").write_text("all:")
    _kept_then_removed(w, "Makefile", "run on arm", "the name of a file or document")
    w.said("node.js is too slow on my laptop")
    _kept_then_removed(w, "node.js", "too slow", "the name of a file or document")


@pytest.mark.parametrize("n,at_once", [(5, True), (6, False)])
def test_a_word_in_many_messages_is_shown_first(w, n, at_once):
    for i in range(n):
        w.said(f"my docker question number {i}")
    if at_once:
        assert f"removed the words of {n} message(s)" in _forget(w, "docker")
    else:
        _kept_then_removed(w, "docker", "docker question", "more than 5 name it")


def test_the_messages_of_removed_facts_are_not_counted_among_the_many(w):
    for i in range(6):
        e = w.said(f"my docker question number {i}")
        if i < 2:
            w.vm.add(f"The user asked docker question {i}.", {"type": "auto", "timestamp": e.timestamp})
    assert "docker question" not in _diary(w) or "removed" in _forget(w, "docker")
    assert "docker" not in _diary(w)


def test_said_finds_nothing_and_says_so(w):
    assert "Nothing was changed" in _forget(w, "docker", items="said")


def test_only_my_reply_names_it_and_only_the_reply_goes(w):
    w.said("how old is that singer?", "Older than your cousin!")
    out = _forget(w, "cousin")
    assert "how old is that singer?" in _diary(w) and "Older than" not in _diary(w)
    assert "removed 1 reply of mine" in out and "words of" not in out


def test_a_waiting_message_does_not_become_a_fact_after_the_forget(w):
    both = f"USER: {OTHER}\nAI: Which one?\nUSER: {NEWS}\nAI: Oh no, your cousin.\nIn the clinic!\nUSER: it is the red one\nAI: ok"
    w.journal.append("smart_memory", {"text": f"USER: {NEWS}\nAI: Sorry.", "user": NEWS, "req_id": "a"})
    w.journal.append("smart_memory", {"text": both, "user": "it is the red one", "req_id": "b"})
    w.journal.append("smart_memory", {"text": f"USER: {OTHER}\nAI: ok", "user": OTHER, "req_id": "c"})
    out = _forget(w, "cousin")
    assert "removed it from 2 message(s) not yet processed" in out
    left = w.journal.load()
    assert [i["data"]["req_id"] for i in left] == ["b", "c"]
    assert left[0]["data"]["text"] == f"USER: {OTHER}\nAI: Which one?\nUSER: it is the red one\nAI: ok"


def test_waiting_messages_that_spilled_over_are_cleaned_too(tmp_path):
    j = MemoryJournal(tmp_path, max_capacity=1)
    for t in (NEWS, OTHER, NEWS):
        j.append("smart_memory", {"text": "USER: " + t, "user": t})
    assert j.edit_pending(lambda it: F.strip_queue_item(it, F.Matcher("cousin").says)) == 2
    assert j.pending_count() == 1 and j.pop_all()[0]["data"]["user"] == OTHER


def test_the_tone_log_keeps_the_reading_and_loses_the_text(w):
    root = w.sm.autobio.root
    w.said(NEWS)
    for name, text in ((SE.JOURNAL_FILENAME, NEWS), (SE.JOURNAL_FILENAME, OTHER), (SE.JOURNAL_FILENAME + ".1", NEWS)):
        SE._append(root / name, {"text": text, "label": "negative", "score": 0.9})
    _forget(w, "cousin")
    rows = [json.loads(x) for x in (root / SE.JOURNAL_FILENAME).read_text().splitlines()]
    assert [r["text"] for r in rows] == ["", OTHER] and rows[0]["label"] == "negative"
    assert NEWS not in (root / (SE.JOURNAL_FILENAME + ".1")).read_text()
    assert ((root / SE.JOURNAL_FILENAME).stat().st_mode & 0o777) == 0o600


def test_the_forget_request_itself_is_not_written_down(w):
    w.sm.capture_turn(trajectory_id="t", user_request="forget that my cousin is in the clinic",
                      tool_names=["knowledge_base"], outcome="failed", final_response="Done, your cousin is forgotten.",
                      failure_reason="no cousin in the clinic", forgot=True)
    text = _diary(w)
    assert "cousin" not in text and "clinic" not in text and "knowledge_base" in text


@pytest.mark.parametrize("rid", ["probe-1", "sched-1", "SYSTEM", "bench-1"])
def test_only_the_owners_own_request_removes_words(w, rid):
    w.said(NEWS)
    _forget(w, "cousin", rid=rid)
    assert "clinic" in _diary(w)


def test_a_list_removes_nothing_and_a_pick_removes_only_its_own_message(w):
    a = w.said("my cousin plays the violin in volos")
    w.said("my cousin is in the clinic now")
    w.vm.add("The user's cousin plays the violin.", {"type": "auto", "timestamp": a.timestamp})
    before = _diary(w)
    _forget(w, "cousin", items="list")
    assert _diary(w) == before
    out = _forget(w, "cousin", items="1")
    assert "violin" not in _diary(w) and "clinic" in _diary(w), out


def test_a_diary_that_cannot_be_rewritten_is_said(w, monkeypatch):
    w.said(NEWS)
    monkeypatch.setattr(type(w.sm.autobio), "forget_rows", MagicMock(side_effect=OSError("disk")))
    out = _forget(w, "cousin")
    assert "⚠️ Diary: could not be cleaned (OSError)" in out and "done" not in out


def test_other_conversations_that_hold_it_are_named(w):
    w.said(NEWS)
    w.sessions = SimpleNamespace(search_messages=MagicMock(return_value=[
        {"session_id": "s1", "text": NEWS}, {"session_id": "s1", "text": "my cousin again"},
        {"session_id": "s2", "text": OTHER}]))
    assert "NOT forgotten, tell the owner: 1 past conversation(s) still hold it" in _forget(w, "cousin")


def test_the_words_of_a_long_text_must_stand_in_one_sentence():
    m = F.Matcher("cousin clinic")
    long = "My cousin called about the boat. " + "The weather was fine all week. " * 12
    assert not m.says(long + "The clinic for bikes is closed.") and m.says(long + "He, my cousin, is in the clinic.")


def test_a_second_telling_of_a_forgotten_fact_goes_and_a_nearby_turn_does_not():
    at = dt.datetime(2026, 12, 20, 10, 0, 0, tzinfo=dt.timezone.utc)
    stamp = lambda s: (at + dt.timedelta(seconds=s)).isoformat()
    m = F.Matcher("", [(FACT, stamp(0))])
    assert m.same_turn(stamp(1.9)) and not m.same_turn(stamp(2.5)) and not m.same_turn("")
    assert m.says("tomorrow i visit my cousin in that clinic in volos")
    assert not m.says("my cousin called, he wants to sell his boat in the summer")


def test_the_agents_own_tool_hands_over_the_stores(w):
    """The registry passes them: a tool without them would report success and clean nothing."""
    from ghost_agent.memory.scratchpad import Scratchpad
    from ghost_agent.tools.registry import get_available_tools
    w.pad = Scratchpad()
    w.pad.set("packing", "cousin in the clinic, bring clothes")
    w.said(NEWS)
    w.journal.append("smart_memory", {"text": "USER: " + NEWS, "user": NEWS})
    ctx = MagicMock()
    ctx.sandbox_dir, ctx.memory_system, ctx.profile_memory, ctx.graph_memory = w.root, w.vm, w.pm, w.gm
    ctx.self_model, ctx.journal, ctx.scratchpad = w.sm, w.journal, w.pad
    ctx.session_store = SimpleNamespace(search_messages=MagicMock(return_value=[{"session_id": "a", "text": NEWS}]))
    ctx.project_store = ctx.episodic_memory = ctx.current_project_id = None
    token = request_id_context.set("req-1")
    try:
        out = str(asyncio.run(get_available_tools(ctx)["knowledge_base"](action="forget", target="cousin")))
    finally:
        request_id_context.reset(token)
    assert "cousin" not in _diary(w) and w.journal.pending_count() == 0
    assert "'packing'" in out and "1 past conversation(s) still hold it" in out


def test_what_the_target_and_the_removed_fact_must_share_with_a_message(w):
    w.pm.update("root", "name", "Elena Markou")
    assert not F.Matcher("Elena Markou", [], w.pm).says("Elena Markou here, my bike is broken")
    m = F.Matcher("", [("The user's cousin Markos bought a red wooden sailing boat in Volos harbour last summer.", None)])
    assert m.says("my cousin Markos bought a red wooden sailing boat in Volos harbour")
    assert not m.says("show me the red wooden sailing boat in the harbour next summer")
    assert not m.says("my cousin Markos is tall")                                      # two words
    assert not m.says("last summer my cousin painted the harbour kitchen red")


def test_the_time_alone_finds_the_message_of_a_removed_fact(w):
    exp = w.said("he is out of there, thank god")
    w.vm.add("The user's cousin Markos left the clinic.", {"type": "auto", "timestamp": exp.timestamp})
    _forget(w, "Markos")
    assert "thank god" not in _diary(w)


def test_the_default_forget_takes_every_message_on_the_name(w):
    a = w.said("my cousin plays the violin")
    w.said("my cousin is moving house")
    w.vm.add("The user's cousin plays the violin.", {"type": "auto", "timestamp": a.timestamp})
    _forget(w, "cousin")
    assert "violin" not in _diary(w) and "moving house" not in _diary(w)


def test_a_waiting_item_goes_when_its_own_message_or_all_it_holds_is_to_be_forgotten():
    m = F.Matcher("cousin")
    item = lambda text, **d: {"type": "smart_memory", "data": {"text": text, **d}}
    assert F.strip_queue_item(item(f"USER: {OTHER}\nAI: ok\nUSER: {NEWS}", user=NEWS), m.says) == (None, True)
    assert F.strip_queue_item(item(f"USER: {NEWS}\nAI: ok"), m.says) == (None, True)
    assert F.strip_queue_item(item(f"USER: {OTHER}\nAI: ok\nUSER: {NEWS}\nAI: ok"), m.says) == (None, True)
    assert F.strip_queue_item(item("[a photo]", user=NEWS), m.says) == (None, True)
    kept = item(f"USER: {OTHER}", user=OTHER)
    assert F.strip_queue_item(kept, m.says) == (kept, False) and F.strip_queue_item({"type": "x"}, m.says) == ({"type": "x"}, False)


def test_a_channel_member_removes_nothing(w):
    from ghost_agent.utils.logging import requester_role_context
    w.said(NEWS)
    said = {"self_model": w.sm, "journal": w.journal, "session_store": None}
    rid, role = request_id_context.set("req-1"), requester_role_context.set("member")
    try:
        assert asyncio.run(M._forget_words("cousin", [], said, w.pm)) == []
    finally:
        requester_role_context.reset(role)
        request_id_context.reset(rid)
    assert "clinic" in _diary(w)


@pytest.mark.parametrize("action,written", [("forget", False), ("query", True)])
def test_the_end_of_a_turn_that_ran_a_forget_writes_no_words(w, tmp_path, monkeypatch, action, written):
    from collections import OrderedDict
    from ghost_agent.core import agent as A
    from ghost_agent.distill.collector import TrajectoryCollector
    monkeypatch.setattr(A, "turn_origin", lambda ctx: "user")
    ctx = MagicMock()
    ctx.trajectory_collector = TrajectoryCollector(root=tmp_path / "tr", session_id="s")
    ctx._recent_trajectories_for_correction = OrderedDict()
    ctx.self_model, ctx.profile_memory = w.sm, w.pm
    agent = A.GhostAgent.__new__(A.GhostAgent)
    agent.context = ctx
    ask = "forget that my cousin is in the clinic"
    call = {"id": "c0", "function": {"name": "knowledge_base",
                                     "arguments": json.dumps({"action": action, "target": "cousin clinic"})}}
    agent._record_turn_trajectory(
        messages=[{"role": "user", "content": ask}, {"role": "assistant", "tool_calls": [call]},
                  {"role": "tool", "tool_call_id": "c0", "name": "knowledge_base", "content": "done"},
                  {"role": "assistant", "content": "Your cousin's news is gone."}],
        final_content="Your cousin's news is gone.", req_id="req-1", model="m", trajectory_id="f" * 32, user_request=ask)
    assert "knowledge_base" in _diary(w) and ("clinic" in _diary(w)) is written


def test_a_leg_that_fails_does_not_hide_what_another_did(w, monkeypatch):
    w.said(NEWS)
    monkeypatch.setattr(SE, "forget_texts", MagicMock(side_effect=OSError("disk")))
    out = _forget(w, "cousin")
    assert "✅ Diary: removed the words of 1 message(s), each as a whole." in out and "⚠️ Tone log: could not be cleaned" in out
    assert "Nothing was changed" not in out


def test_the_tone_log_loses_a_message_found_only_by_its_time(w):
    exp = w.said("he is out of there, thank god")
    SE._append(w.sm.autobio.root / SE.JOURNAL_FILENAME, {"text": "he is out of there, thank god", "label": "positive"})
    w.vm.add("The user's cousin Markos left the clinic.", {"type": "auto", "timestamp": exp.timestamp})
    _forget(w, "Markos")
    assert "thank god" not in (w.sm.autobio.root / SE.JOURNAL_FILENAME).read_text()


# ── the independent review's cases ──────────────────────────────────────────

def test_the_reason_a_turn_failed_goes_and_does_not_come_back(w):
    e = w.sm.capture_turn(trajectory_id="tr1", user_request=NEWS, tool_names=["browser"], outcome="failed",
                          final_response="x", failure_reason="no page for the cousin at Volos clinic")
    _forget(w, "cousin")
    w.sm.autobio.update_outcome("tr1", "passed")
    w.sm.autobio.update_outcome("tr1", "failed", failure_reason="the clinic page is gone")
    row = next(w.sm.autobio.iter_experiences())
    assert (row.id, row.summary, row.outcome, row.tools_used) == (e.id, FORGOTTEN_SUMMARY, "failed", ["browser"])


def test_a_batch_the_drain_holds_is_cleaned_wherever_it_goes(w):
    """The drain takes the queue, the owner returns and forgets, the drain puts the rest back."""
    for i, t in enumerate((NEWS, OTHER)):
        w.journal.append("smart_memory", {"text": "USER: " + t, "user": t, "req_id": str(i)})
    batch = w.journal.pop_all()
    assert "removed it from 1 message(s) not yet processed" in _forget(w, "cousin")
    assert [i["data"]["user"] for i in w.journal.inflight()] == [OTHER]            # what a crash would bring back
    assert w.journal.after_forgets(batch[0]) is None and w.journal.after_forgets(batch[1]) is batch[1]
    w.journal.push_front(batch)
    assert [i["data"]["user"] for i in w.journal.pop_all()] == [OTHER]


def test_news_told_again_after_the_forget_is_new(w):
    _forget(w, "cousin")
    w.journal.append("smart_memory", {"text": "USER: " + NEWS, "user": NEWS})
    (item,) = w.journal.pop_all()
    assert w.journal.after_forgets(item) is item


async def test_the_drain_reads_an_item_as_the_forgets_left_it(w, monkeypatch):
    from ghost_agent.core.agent import GhostAgent
    agent = GhostAgent.__new__(GhostAgent)
    agent.context = SimpleNamespace(journal=w.journal, args=SimpleNamespace(smart_memory=0.9))
    read = []

    async def task(text, *a, **k):
        read.append(text)
        w.journal.edit_pending(lambda it: F.strip_queue_item(it, F.Matcher("cousin").says))     # forgotten meanwhile
        return "extracted"
    agent.run_smart_memory_task = task
    for t, arc in ((OTHER, OTHER), (NEWS, NEWS), ("the sink drips", f"{NEWS}\nAI: oh\nUSER: the sink drips")):
        w.journal.append("smart_memory", {"text": "USER: " + arc, "user": t, "model": "m"})
    await agent.process_journal_queue(respect_idle=False)
    assert read == ["USER: " + OTHER, "USER: the sink drips"] and w.journal.inflight() == []


def test_a_waiting_message_stays_when_only_my_reply_names_it():
    text = f"USER: {OTHER}\nAI: ok, and get well to your cousin"
    item, changed = F.strip_queue_item({"data": {"text": text, "user": OTHER}}, F.Matcher("cousin").says)
    assert changed and item["data"] == {"text": f"USER: {OTHER}\n", "user": OTHER}


# ── the second review's cases ───────────────────────────────────────────────

def test_a_complete_forget_reports_no_trouble(w):
    exp = w.said(NEWS)
    w.vm.add(FACT, {"type": "auto", "timestamp": exp.timestamp})
    SE._append(w.sm.autobio.root / SE.JOURNAL_FILENAME, {"text": NEWS})        # no rotated ".1" yet
    out = _forget(w, "cousin")
    assert "⚠️" not in out and "— done:" in out
    w.said(NEWS)
    assert "⚠️" not in _forget(w, "cousin")


@pytest.mark.parametrize("when", ["memory extract", "memory matter", "never"])
async def test_a_message_forgotten_while_it_is_being_read_becomes_no_fact(w, when):
    from unittest.mock import AsyncMock
    from ghost_agent.core.agent import GhostAgent, GhostContext
    ctx = MagicMock(spec=GhostContext)
    ctx.args, ctx.memory_system, ctx.graph_memory = MagicMock(smart_memory=0.5), MagicMock(), w.gm
    ctx.memory_system.add = MagicMock(return_value=True)
    ctx.profile_memory, ctx.journal, ctx.llm_client = w.pm, w.journal, MagicMock()
    ctx.adaptive_threshold = ctx.project_store = ctx.current_project_id = None

    async def chat(payload, **kw):
        if kw["task_label"] == when:
            w.journal.edit_pending(lambda it: F.strip_queue_item(it, F.Matcher("cousin").says))
        body = ({"score": 0.95, "fact": "The user's cousin is in the clinic.", "profile_update": {
            "category": "relationships", "key": "cousin", "value": "is in the clinic"}} if kw["task_label"] == "memory extract"
                else {"same_as": 0, "ongoing": False, "lasting": True})
        return {"choices": [{"message": {"content": json.dumps(body)}}]}
    ctx.llm_client.chat_completion = AsyncMock(side_effect=chat)
    text = "my cousin is in the clinic"
    out = await GhostAgent(ctx).run_smart_memory_task("USER: " + text, "m", 0.5, as_of=1.0, owner_text=text)
    assert ctx.memory_system.add.called is (when == "never")
    assert ("clinic" in json.dumps(w.pm.load())) is (when != "memory extract")
    assert when == "never" or getattr(out, "reason", "") == "the owner had it forgotten"


def test_a_file_with_a_fact_about_it_is_still_a_file(w):
    w.said("fix the makefile so the tests run on arm")
    (w.root / "Makefile").write_text("all:")
    w.vm.add("The user's Makefile builds for arm.", {"type": "auto", "timestamp": "2026-01-01T00:00:00Z"})
    out = _forget(w, "Makefile")
    assert "Forgot fact" in out and "Deleted" in out and "run on arm" in _diary(w) and "items='said'" in out


def test_one_waiting_message_is_counted_once_and_leaves_no_copy(w):
    w.journal.append("smart_memory", {"text": "USER: " + NEWS, "user": NEWS})
    w.journal.push_front(w.journal.pop_all())                    # the owner returned: queue and staging file hold it
    assert "removed it from 1 message(s)" in _forget(w, "cousin")
    assert w.journal.inflight() == [] and w.journal.pending_count() == 0


async def test_an_item_trimmed_while_it_is_read_is_not_read_twice(w):
    from ghost_agent.core.agent import GhostAgent
    agent = GhostAgent.__new__(GhostAgent)
    agent.context = SimpleNamespace(journal=w.journal, args=SimpleNamespace(smart_memory=0.9))

    async def task(text, *a, **k):
        w.journal.edit_pending(lambda it: F.strip_queue_item(it, F.Matcher("cousin").says))
        return "extracted"
    agent.run_smart_memory_task = task
    w.journal.append("smart_memory", {"text": f"USER: {NEWS}\nAI: oh\nUSER: {OTHER}", "user": OTHER, "model": "m"})
    await agent.process_journal_queue(respect_idle=False)
    assert w.journal.inflight() == []


def test_said_does_not_say_none_when_it_could_not_look(w, monkeypatch):
    w.said(NEWS)
    out = _forget(w, "cousin", rid="probe-1", items="said")
    assert "NOT removed" in out and "was found" not in out and "clinic" in _diary(w)
    monkeypatch.setattr(type(w.sm.autobio), "forget_rows", MagicMock(side_effect=OSError("disk")))
    out = _forget(w, "cousin", items="said")
    assert "not complete" in out and "was found" not in out
    w.pm._degraded = True
    assert "the profile cannot be read" in _forget(w, "cousin", items="said")


def test_a_common_word_is_shown_first(w):
    w.said("my birthday is on the 5th of may")
    _kept_then_removed(w, "birthday", "5th of may", "it is a common word")


def test_the_tone_log_loses_exactly_the_removed_message(w):
    path = w.sm.autobio.root / SE.JOURNAL_FILENAME
    long = "and then we drove all the way back to the harbour at night because he had left his keys on the boat again"
    for text in ("WHAT ABOUT HIM THEN MY FRIEND", long):
        exp = w.said(text)
        w.vm.add(f"The user's cousin Markos, {len(text)}.", {"type": "auto", "timestamp": exp.timestamp})
        SE._append(path, {"text": SE.prepare_text(text)})
    SE._append(path, {"text": "what about him then my friend who sold me the bike"})
    _forget(w, "Markos")
    assert [r["text"] for r in map(json.loads, path.read_text().splitlines())] == \
        ["", "", "what about him then my friend who sold me the bike"]


def test_kept_replies_are_named_too(w):
    w.pm.update("work", "office", "a small office in Volos")
    w.said("where did we eat?", "In Volos, by the harbour.")
    out = _forget(w, "Volos")
    assert "1 of my replies name 'Volos' — kept" in out and "The messages:" not in out
    assert "removed 1 reply of mine" in _forget(w, "Volos", items="said")


def test_a_list_confirmed_whole_does_what_the_direct_forget_does(w):
    import re
    a = w.said("he is out of there")
    w.said("my cousin plays the violin")
    w.vm.add("The user's cousin left the clinic.", {"type": "auto", "timestamp": a.timestamp})
    token = re.search(r"confirm='([^']+)'", _forget(w, "cousin", items="list")).group(1)
    _forget(w, "cousin", confirm=token, items="all")
    assert "violin" not in _diary(w) and "out of there" not in _diary(w)


def test_session_starts_are_no_messages(w):
    w.sm.autobio.mark_session_boot()
    w.said(NEWS)
    for target in ("session boot", "boot sector"):
        assert "message(s)" not in _forget(w, target)


def test_a_row_with_an_odd_line_separator_survives_the_rewrite(w):
    a, b = w.said("one\u2028two about my bike"), w.said(OTHER)
    c = w.said("notes\u2028on my cousin")
    _forget(w, "cousin")
    w.sm.autobio.update_outcome("t", "passed")
    rows = list(w.sm.autobio.iter_experiences())
    assert [r.id for r in rows] == [a.id, b.id, c.id] and rows[0].user_first_words == a.user_first_words
    assert "cousin" not in _diary(w)


def test_a_tone_log_that_cannot_be_opened_is_said(w, monkeypatch):
    path = w.sm.autobio.root / SE.JOURNAL_FILENAME
    SE._append(path, {"text": NEWS})
    path.chmod(0)
    try:
        assert "⚠️ Tone log: could not be cleaned (PermissionError)" in _forget(w, "cousin")
    finally:
        path.chmod(0o600)


def test_notes_and_this_conversation_are_named(w):
    from ghost_agent.memory.scratchpad import Scratchpad
    w.pad = Scratchpad()
    w.pad.set("packing", "cousin in the clinic, bring clothes")
    w.pad.set("bike", "chain 9 speed")
    w.pad.set("_state_of_work:s1", "the owner asked about their cousin")          # the system's own, not a note
    w.said(NEWS)
    w.sessions = SimpleNamespace(search_messages=MagicMock(return_value=[]))
    out = _forget(w, "cousin")
    assert "Scratchpad: 1 note(s) of mine name it — kept: 'packing'" in out and "'bike'" not in out
    assert "This conversation keeps what was said in it" in out
    w.said("eva is here")
    assert "not searched (the name is too short" in _forget(w, "Eva")


@pytest.mark.parametrize("action,kept", [("forget", False), ("query", True)])
def test_a_healed_tool_name_is_still_a_forget(w, action, kept):
    """The model wrote "knowledge", the turn ran `knowledge_base`: the diary leaves the words out all the same."""
    from ghost_agent.core.agent import GhostAgent
    agent = GhostAgent.__new__(GhostAgent)
    agent.available_tools = {"knowledge_base": None, "recall": None}
    agent.context = MagicMock()
    agent.context.self_model, agent.context.profile_memory = w.sm, w.pm
    agent.context.trajectory_task_kind = agent.context.trajectory_user_request_override = None
    agent.context.trajectory_extra_static = None
    ask = "what do you know of my cousin in the clinic"
    agent._record_turn_trajectory(messages=[
        {"role": "user", "content": ask},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "knowledge", "arguments": json.dumps({"action": action, "target": "cousin"})}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "knowledge", "content": "done"}],
        final_content="Done.", req_id="req-1", model="m", trajectory_id="t-1", user_request=ask)
    (row,) = w.sm.autobio.iter_experiences()
    assert ("cousin" in _diary(w)) is kept and (row.summary == FORGOTTEN_SUMMARY) is not kept


def test_the_topic_label_goes_with_the_words(w):
    w.sm.capture_turn(trajectory_id="t", user_request=NEWS, tool_names=[], outcome="unknown", final_response="ok",
                      cluster="cousin-visit")
    _forget(w, "cousin")
    assert "cousin" not in _diary(w)
