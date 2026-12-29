"""§5BI: the state notes at the end of a prompt stay where they were sent (core/tail_notes.py).

The model server resumes from the end of an earlier prompt, so what counts is: the messages of one call are the first
messages of the next one, inside a request and from one question to the next. Everyone here is invented."""
import asyncio
import hashlib
import json
import types

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import queued_messages as QM
from ghost_agent.core import tail_notes as T
from ghost_agent.core.agent import GhostAgent
from ghost_agent.utils.logging import request_id_context
from tests._5ao_app import MEMBER
from tests.test_5au_ending import Env, call, text

OPEN = "<system_state_update>"
CLOCK = "### DYNAMIC SYSTEM STATE\nCURRENT TIME: 10:{:02d}\n\n"


def secs(**over):
    s = {"cwd_pin": "SHELL CWD IS /workspace\nuse relative paths\n\n", "time": CLOCK.format(0),
         "scrapbook": "SCRAPBOOK:\nempty\n\n", "owner_rules": "### OWNER RULES\n1. be brief\n\n"}
    s.update(over)
    return s


class Talk:
    """The messages of a conversation and the calls made from them."""

    def __init__(self, room=3_500_000):
        self.rows = [{"role": "system", "content": "SYS"}]
        self.ctx, self.anchor, self.room, self.pending = types.SimpleNamespace(), {}, room, ""

    def ask(self, words, sid="s"):
        self.rows.append({"role": "user", "content": words})
        self.anchor, self.pending, self.start = {"room": self.room}, words, len(self.rows)
        T.carry_in(self.ctx, sid, self.anchor, T.held(self.ctx))
        self.sid = sid
        return self

    def step(self, **over):
        s = secs(**over)
        rows = [dict(m) for m in self.rows]
        whole = A._render_volatile_block("".join(s.values()), self.pending)
        out = T.place(rows, s, self.pending, self.anchor, whole)
        T.carry_out(self.ctx, self.sid, self.anchor)
        return out

    def ran(self, result="result"):
        self.rows += [{"role": "assistant", "content": "a call"}, {"role": "tool", "content": result}]

    def answer(self, words="the answer"):
        """The request ends: its steps leave the conversation."""
        self.rows = self.rows[:self.start] + [{"role": "assistant", "content": words}]


def notes(rows):
    return [m["content"] for m in rows if str(m["content"]).startswith(OPEN)]


# ── inside a request ──────────────────────────────────────────────────────── #

def test_a_step_begins_with_the_whole_call_before_it():
    """Fails where a note is replaced or moved between two calls: the server then has no state to go on from."""
    t = Talk().ask("find the slow disk")
    prev = t.step()
    for n in range(1, 9):
        t.ran(f"result {n}")
        cur = t.step(scrapbook=f"SCRAPBOOK:\nnote {n // 2}\n\n", time=CLOCK.format(n),
                     task_state=f"### TASK STATE\nTool calls so far: {n} over {n} turn(s).\nDeleted this request: `f{n // 3}`\n\n")
        assert cur[:len(prev)] == prev
        prev = cur


def test_nothing_new_sends_nothing():
    """Fails where a note is repeated word for word, or a counter alone is worth one."""
    t = Talk().ask("find the slow disk")
    t.step()
    for n in range(1, 5):
        t.ran()
        out = t.step(time=CLOCK.format(n),
                     task_state=f"### TASK STATE\nTool calls so far: {n} over {n} turn(s).\nRan: execute ×{n}\n\n")
        assert out[-1]["role"] == "tool" and len(notes(out)) == 1
        assert t.anchor["sent_chars"] == 0


def test_a_failure_count_alone_is_not_news_and_a_new_failure_is():
    """Fails where the counters are cut together with what they count."""
    line = "### TASK STATE\nTool calls so far: {0}\nLast failure ({0} so far): `execute`: {1}\n\n"
    t = Talk().ask("q")
    t.step(task_state=line.format(1, "no such table"))
    t.ran()
    assert t.step(task_state=line.format(2, "no such table"))[-1]["role"] == "tool"
    t.ran()
    assert "disk is full" in t.step(task_state=line.format(3, "disk is full"))[-1]["content"]


def test_the_clock_alone_waits_and_goes_with_other_news(monkeypatch):
    """Fails where every new minute costs a note, or where the shown time never moves in a long request."""
    now = [1000.0]
    monkeypatch.setattr(T.time, "monotonic", lambda: now[0])
    t = Talk().ask("q")
    t.step()
    t.ran()
    now[0] += 60
    assert t.step(time=CLOCK.format(1))[-1]["role"] == "tool"
    t.ran()
    out = t.step(time=CLOCK.format(2), scrapbook="SCRAPBOOK:\nx\n\n")
    assert "10:02" in out[-1]["content"]
    t.ran()
    now[0] += T.TIME_ALONE_S - 1
    assert t.step(time=CLOCK.format(7), scrapbook="SCRAPBOOK:\nx\n\n")[-1]["role"] == "tool"
    now[0] += 2
    assert "10:08" in t.step(time=CLOCK.format(8), scrapbook="SCRAPBOOK:\nx\n\n")[-1]["content"]


def test_a_changed_section_names_what_it_replaces():
    """Fails where the old working folder and the new one stand side by side with nothing between them."""
    t = Talk().ask("open the shop project")
    t.step()
    t.ran()
    last = t.step(cwd_pin="SHELL CWD IS /workspace/projects/shop\nuse relative paths\n\n", owner_rules="")[-1]["content"]
    assert '(This replaces "SHELL CWD IS /workspace":)\nSHELL CWD IS /workspace/projects/shop' in last
    assert '(The earlier "### OWNER RULES" section no longer applies.)' in last
    assert "replaces the earlier copy" in last and "SCRAPBOOK" not in last
    t.ran()
    again = t.step(cwd_pin="SHELL CWD IS /workspace/projects/shop\nuse relative paths\n\n", owner_rules="")
    assert again[-1]["role"] == "tool", "said once"


def test_a_long_section_goes_as_its_lines_against_the_copy_shown_last():
    """Fails where changed lines are counted from the first copy: a line that came and went is never taken back."""
    base = "### CURRENT PROJECT\nTITLE: shop\n" + "".join(f"file {i}.py — a module of the shop\n" for i in range(80))
    t = Talk().ask("q")
    t.step(**{"briefing:p": base})
    t.ran()
    one = t.step(**{"briefing:p": base + "BLOCKED: no key\n"})[-1]["content"]
    assert "+ BLOCKED: no key" in one and "file 3.py" not in one and len(one) < 900
    t.ran()
    two = t.step(**{"briefing:p": base})[-1]["content"]
    assert "− BLOCKED: no key" in two


def test_a_capped_listing_goes_as_lines_too():
    """Fails where a listing past its 200 entries is kept whole again after every write."""
    def listing(n):
        return ("CURRENT SANDBOX STATE:\n900 entries under /workspace\n" + "".join(f"  dir/file{i}.txt\n" for i in range(200))
                + "  ... 700 more files NOT shown\n" + f"  new{n}.py\n\n")
    t = Talk().ask("q")
    t.step(**{"sandbox_state:": listing(0)})
    t.ran()
    out = t.step(**{"sandbox_state:": listing(1)})[-1]["content"]
    assert "+   new1.py" in out and "−   new0.py" in out and len(out) < 1000


def test_a_whole_listing_goes_as_files_added_and_removed():
    """Fails where a listing that can be read entry by entry is given as loose lines among their neighbours."""
    def listing(names):
        return f"CURRENT SANDBOX STATE:\n{len(names)} entries under /workspace\n" + "".join(f"  {x}\n" for x in names) + "\n"
    names = [f"dir/file{i}.txt" for i in range(60)]
    t = Talk().ask("q")
    t.step(**{"sandbox_state:": listing(names)})
    t.ran()
    out = t.step(**{"sandbox_state:": listing(names[1:] + ["new.py"])})[-1]["content"]
    assert "Added:\n  new.py\nRemoved: `dir/file0.txt`" in out and "file30" not in out


def test_a_line_of_a_listing_that_is_no_file_is_not_lost():
    """Fails where only the files of two listings are compared: "[Not listed — …]" came, changed or went unsaid."""
    def tree(tail=""):
        return ("CURRENT SANDBOX STATE:\n60 entries under the workspace root (files):\n"
                + "".join(f"  file_{i}.txt\n" for i in range(60)) + tail + "\n")
    t = Talk().ask("q")
    t.step(sandbox_state=tree())
    for tail in ("[Not listed — empty folders: reports/]\n", "[Not listed — empty folders: reports/, charts/]\n"):
        t.ran()
        last = t.step(sandbox_state=tree(tail))[-1]["content"]
        assert tail.strip() in last and "file_7.txt" not in last


def test_after_a_condensing_what_still_fits_stays():
    """Fails where one changed old result throws away every note before it, or where a note stays behind a text that
    is no longer the one it was written after."""
    t = Talk().ask("q")
    first = t.step()
    t.ran("a long result")
    t.step(scrapbook="SCRAPBOOK:\none\n\n")
    t.ran("another")
    t.step(scrapbook="SCRAPBOOK:\ntwo\n\n")
    t.rows[3] = {"role": "tool", "content": "(shortened)"}
    out = t.step(scrapbook="SCRAPBOOK:\ntwo\n\n")
    assert out[:len(first)] == first
    assert len(notes(out)) == 2 and "two" in notes(out)[-1] and "one" not in "".join(notes(out))
    t.rows[1] = {"role": "user", "content": "another first message"}
    out = t.step(scrapbook="SCRAPBOOK:\ntwo\n\n")
    assert len(notes(out)) == 1 and "OWNER RULES" in out[-1]["content"] and t.anchor["last"].startswith("whole")


def test_the_request_is_quoted_again_far_from_its_last_quote():
    """Fails where a long request never names its task again after a hundred thousand characters of results."""
    t = Talk().ask("find the slow disk")
    t.step()
    t.ran("x" * (T.REMIND_CHARS + 1))
    assert 'The request is still "find the slow disk"' in t.step()[-1]["content"]
    t.ran()
    assert t.step()[-1]["role"] == "tool"


@pytest.mark.parametrize("row,named", [("SYSTEM ALERT: the last call was cut off.", True),
                                       ("<tool_response>\nresult\n</tool_response>", False)])
def test_an_alert_is_not_the_last_thing_read(row, named):
    """Fails where the prompt ends in the agent's own alert, a user-role message, and nothing names the request."""
    t = Talk().ask("find the slow disk")
    t.step()
    t.ran()
    t.rows.append({"role": "user", "content": row})
    out = t.step()
    assert ('still "find the slow disk"' in out[-1]["content"]) is named
    t.ran()
    assert t.step()[-1]["role"] == "tool"


def test_kept_notes_have_a_limit():
    """Fails where a section that changes whole at every step fills the window with its old copies."""
    t = Talk(room=100_000).ask("q")
    for n in range(80):
        out = t.step(scrapbook="SCRAPBOOK:\n" + f"{n} words " * 90 + "\n\n")
        t.ran()
        assert sum(map(len, notes(out))) < 32_000
    assert t.anchor["over_chars"] == max(0, sum(map(len, notes(out))) - len(
        A._render_volatile_block("".join(secs(scrapbook="SCRAPBOOK:\n" + "79 words " * 90 + "\n\n").values()), "q")))


def test_a_message_sent_while_the_work_runs_is_named_at_once():
    """Fails where the note still says that nothing new was sent."""
    tok = QM.begin_request()
    try:
        t = Talk().ask("write the report")
        t.step()
        t.ran()
        QM.note_delivered("in English please")
        t.rows.append({"role": "user", "content": QM.QUEUED_LABEL + " in English please"})
        last = t.step()[-1]["content"]
        assert 'PENDING REQUEST: "write the report"' in last and "while you worked" in last
        assert "are over" not in last, "it is still the same request"
        t.ran()
        assert t.step()[-1]["role"] == "tool"
    finally:
        QM.end_request(tok)


# ── from one question to the next ─────────────────────────────────────────── #

def test_the_next_question_begins_with_the_first_call_of_the_one_before():
    """Fails where the note leaves the conversation with its question, or where a later step's note stays behind."""
    t = Talk().ask("which disk is slow?")
    first = t.step()
    t.ran()
    t.step(scrapbook="SCRAPBOOK:\nonly this request\n\n")
    t.answer("sdb")
    second = t.ask("and the network?").step()
    assert second[:len(first)] == first
    assert not any("only this request" in x for x in notes(second))
    last = second[-1]["content"]
    assert 'PENDING REQUEST: "and the network?"' in last and "earlier updates are over" in last
    assert "still in force as shown last" in last and "OWNER RULES" in last and "be brief" not in last
    t.answer()
    assert t.ask("thanks").step()[:len(second)] == second


def test_the_same_words_twice_are_two_requests():
    """Fails where a second "ok" gets no note and the model reads the first one as pending."""
    t = Talk().ask("ok")
    t.step()
    t.answer()
    assert 'PENDING REQUEST: "ok"' in t.ask("ok").step()[-1]["content"]


def test_recalled_memory_of_a_new_question_keeps_its_heading_and_replaces_the_old():
    """Fails where recalled text of other conversations stands under no heading, or the last question's stays in force."""
    t = Talk().ask("one")
    ctx = {"request_context": A._REQUEST_CONTEXT_HEAD + "\n\n"}
    t.step(**ctx, rc_memory="### MEMORY\nMarkos sails\n\n")
    t.answer()
    last = t.ask("two").step(**ctx, rc_memory="### MEMORY\nKosmas cooks\n\n")[-1]["content"]
    assert last.index(A._REQUEST_CONTEXT_HEAD) < last.index("Kosmas cooks") and "Markos" not in last
    t.answer()
    last = t.ask("three").step(request_context="", rc_memory="")[-1]["content"]
    assert '(The earlier "### MEMORY" section no longer applies.)' in last


def test_a_long_conversation_shows_the_whole_state_again_without_moving_anything():
    """Fails where the owner's rules were last said a hundred thousand characters ago."""
    t = Talk().ask("one")
    t.step()
    t.answer("x" * (T.WHOLE_AGAIN_CHARS + 1))
    prev = t.ask("two").step()
    assert "be brief" in prev[-1]["content"] and T.WHOLE_AGAIN.strip() in prev[-1]["content"]
    t.answer()
    third = t.ask("three").step()
    assert third[:len(prev)] == prev and "be brief" not in third[-1]["content"]


def test_an_edited_or_shortened_conversation_starts_whole():
    """Fails where a note of a question that is no longer there is shown."""
    t = Talk().ask("a secret question")
    t.step(scrapbook="SCRAPBOOK:\nof the secret question\n\n")
    t.answer()
    t.rows = t.rows[:1]
    out = t.ask("something else").step()
    assert len(notes(out)) == 1 and "be brief" in out[-1]["content"] and "secret" not in out[-1]["content"]


def test_forget_and_clear_drop_what_is_carried():
    """Fails where a forgotten fact, or a cleared conversation, comes back out of an old note."""
    for drop in (lambda t: T.forget(t.ctx, "s"), lambda t: T.forget_all()):
        t = Talk().ask("one")
        t.step(rc_memory="### MEMORY\nMarkos sails\n\n")
        t.answer()
        drop(t)
        assert "Markos" not in json.dumps(t.ask("two").step())


def test_a_request_that_forgets_does_not_carry_its_own_note_on():
    """Fails where a later step of the same request puts the note back into the store."""
    t = Talk().ask("forget Markos")
    t.step(rc_memory="### MEMORY\nMarkos sails\n\n")
    T.forget_all()
    t.ran()
    t.step(rc_memory="### MEMORY\nMarkos sails\n\n")
    t.answer()
    assert "Markos sails" not in json.dumps(t.ask("two").step())


def test_the_forget_tool_drops_them(tmp_path):
    """Fails where a forget by the tool leaves the carried notes (recalled memory) as they were."""
    from ghost_agent.memory.profile import ProfileMemory
    from ghost_agent.tools import memory as M
    pm = ProfileMemory(tmp_path)
    pm.update("hobbies", "sport", "sailing")
    before, token = T._FORGOTTEN[0], request_id_context.set("req-1")
    try:
        out = asyncio.run(M.tool_knowledge_base(action="forget", target="sailing", sandbox_dir=tmp_path,
                                                memory_system=_NoVectors(), profile_memory=pm, graph_memory=None))
    finally:
        request_id_context.reset(token)
    assert T._FORGOTTEN[0] > before, out


class _NoVectors:
    collection = None

    def __getattr__(self, name):
        return lambda *a, **k: []


MARK = "Markos sails the blue ferry"


class _Rec:
    """The one attribute of the self model that is read here."""

    def __init__(self, root):
        from ghost_agent.selfhood.autobiographical import AutobiographicalMemory
        self.autobio = AutobiographicalMemory(root)


@pytest.fixture
def stores(tmp_path):
    """Every store a note can be made from, real ones, each with one thing in it that stays."""
    from ghost_agent.core import owner_rules as OR
    from ghost_agent.memory.fact_ledger import FactLedger
    from ghost_agent.memory.graph import GraphMemory
    from ghost_agent.memory.profile import ProfileMemory
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.memory.scratchpad import Scratchpad
    from ghost_agent.memory.store_lock import release_writer_lock
    from ghost_agent.memory.vector import VectorMemory
    from ghost_agent.selfhood.autobiographical import Experience
    mem = tmp_path / "system" / "memory"
    mem.mkdir(parents=True)
    c = types.SimpleNamespace(
        memory_dir=mem, profile_memory=ProfileMemory(mem), graph_memory=GraphMemory(mem), scratchpad=Scratchpad(),
        memory_system=VectorMemory(mem, "http://mock-url"), project_store=ProjectStore(mem, tmp_path / "sandbox"),
        fact_ledger=FactLedger(mem), self_model=_Rec(tmp_path / "self"), experience_memory=None, home=tmp_path)
    c.profile_memory.update("hobbies", "sport", "sailing")
    c.graph_memory.add_triplets([{"subject": "markos", "predicate": "SAILS", "object": "blue ferry"}])
    c.memory_system.add(MARK, {"type": "manual"})
    c.memory_system.ingest_document("ferry.txt", ["the timetable of the blue ferry"])
    c.scratchpad.set("pin", MARK)
    OR.rule_command("learn this rule: name the ferry in every answer", tmp_path / "system")
    assert OR.rules(tmp_path / "system")
    c.pid = c.project_store.create_project("Ferry app", goal=MARK)
    c.tid = c.project_store.add_task(c.pid, "draw the ferry")
    c.fact_ledger.record(store="profile", category="hobbies", key="sport", value="sailing", event="stated")
    assert c.fact_ledger.count()
    for _ in range(3):
        c.self_model.autobio.append(Experience(summary=MARK, user_first_words=MARK))
    yield c
    release_writer_lock(mem)


def _kb(c, **kw):
    from ghost_agent.tools import memory as M
    return asyncio.run(M.tool_knowledge_base(sandbox_dir=c.home, memory_system=c.memory_system, profile_memory=c.profile_memory,
                                             graph_memory=c.graph_memory, scratchpad=c.scratchpad, **kw))


def _profile(c, value):
    from ghost_agent.tools import memory as M
    return asyncio.run(M.tool_update_profile("hobbies", "sport", value, profile_memory=c.profile_memory))


def _pad(c, **kw):
    from ghost_agent.tools import memory as M
    return asyncio.run(M.tool_scratchpad(scratchpad=c.scratchpad, **kw))


def _rule(c, *words):
    from ghost_agent.core import owner_rules as OR
    return [OR.rule_command(w, c.memory_dir.parent) for w in words]


def _reword(c):
    from ghost_agent.core import owner_rules as OR
    f = next(x for x in (c.memory_dir.parent).glob("*.json") if "name the ferry" in x.read_text())
    f.write_text(f.read_text().replace("name the ferry", "name the boat"))
    assert "boat" in OR.rules(c.memory_dir.parent)[0]["rule"]


def _sql(c, sql):
    import sqlite3
    with sqlite3.connect(c.graph_memory.db_path) as conn:
        conn.execute(sql)


WAYS = {
    "reset_all": lambda c: _kb(c, action="reset_all"),
    "forget": lambda c: _kb(c, action="forget", target="markos"),
    "forget a document": lambda c: _kb(c, action="forget", target="ferry.txt"),
    "a document removed by its sweep": lambda c: c.memory_system.delete_document_by_name("ferry.txt"),
    "a profile field emptied": lambda c: _profile(c, ""),
    "a profile field replaced": lambda c: (_profile(c, ""), _profile(c, "chess")),
    "a profile field deleted in the store": lambda c: c.profile_memory.delete("hobbies", "sport"),
    "one value of a profile field": lambda c: c.profile_memory.prune_value("hobbies", "sport", "sailing"),
    "the profile file put back from a backup": lambda c: (c.home / "system/memory/user_profile.json").write_text("{}"),
    "a fact deleted": lambda c: c.graph_memory.delete_edge("markos", "SAILS", "blue ferry"),
    "a fact no longer true": lambda c: _sql(c, "UPDATE triplets SET valid_until = '2026-12-29'"),
    "a memory corrected": lambda c: c.memory_system.correct_fragment(MARK, "Markos sails the red ferry"),
    "a memory deleted": lambda c: c.memory_system.delete_fragment(MARK),
    "a rule forgotten": lambda c: _rule(c, "forget rule 1", "confirm forget rule 1"),
    "all rules forgotten": lambda c: _rule(c, "forget all my rules", "confirm forget all my rules"),
    "a rule reworded in its file": _reword,
    "a scratchpad note deleted": lambda c: _pad(c, action="delete", key="pin"),
    "a scratchpad note replaced": lambda c: _pad(c, action="set", key="pin", value="nothing"),
    "the scratchpad cleared": lambda c: _pad(c, action="clear"),
    "a project deleted": lambda c: c.project_store.delete_project(c.pid, hard=True),
    "a project's goal changed": lambda c: c.project_store.update_project(c.pid, goal="an app"),
    "a task deleted": lambda c: c.project_store.delete_task(c.tid),
    "the diary": lambda c: c.self_model.autobio.forget_rows(lambda e: "all"),
    "the fact history": lambda c: c.fact_ledger.forget_mentions(lambda text: "sailing" in text),
    "a store that can no longer be read": lambda c: setattr(c, "graph_memory", object()),
    "a store that is no longer there": lambda c: setattr(c, "graph_memory", None),
}


@pytest.mark.parametrize("way", WAYS)
def test_nothing_that_was_removed_stays_in_a_carried_note(stores, way):
    """Fails where a note of an earlier question still tells the model what the owner had forgotten, corrected or
    replaced since (it had only the forget tool's word for it: `reset_all` and an emptied profile field kept it)."""
    t = Talk()
    t.ctx = stores
    t.ask("one").step(rc_memory=f"### MEMORY\n{MARK}\n\n")
    t.answer()
    token = request_id_context.set("req-1")
    try:
        said = WAYS[way](stores)
    finally:
        request_id_context.reset(token)
    assert MARK not in json.dumps(t.ask("two").step()), said


def test_what_only_adds_keeps_the_notes(stores):
    """Fails where the ordinary work of a conversation drops the notes: each question then reads everything again."""
    from ghost_agent.selfhood.autobiographical import Experience
    c, t = stores, Talk()
    t.ctx = c
    c.memory_system.collection.add(ids=["e1"], documents=["an episode"], metadatas=[{"type": "episode"}])
    c.scratchpad.set("__job__", "running")
    first = t.ask("one").step(rc_memory="### MEMORY\nthe ferry is blue\n\n")
    t.answer()
    c.profile_memory.update("hobbies", "game", "chess")
    c.profile_memory.update("hobbies", "sport", "sailing")
    c.graph_memory.add_triplets([{"subject": "elena", "predicate": "LIVES_IN", "object": "kos"},
                                 {"subject": "markos", "predicate": "SAILS", "object": "blue ferry"}])
    c.memory_system.add("Elena lives in Kos", {"type": "auto"})
    c.memory_system.ingest_document("kos.txt", ["the harbour of Kos"])
    c.scratchpad.set("second", "a note")
    c.project_store.update_task(c.tid, status="DONE", result_summary="drawn")
    c.project_store.add_task(c.pid, "paint it")
    _rule(c, "learn this rule: be brief")
    c.self_model.autobio.append(Experience(summary="one more", user_first_words="one more"))
    c.memory_system.collection.delete(ids=["e1"])          # the oldest episode makes room for a new one
    c.scratchpad.set("__job__", "done")
    out = t.ask("two").step()
    assert out[:len(first)] == first


def test_the_marks_of_what_is_stored_hold_none_of_its_words(stores):
    """Fails where the record that notices a forget keeps the forgotten words itself."""
    marks = T.held(stores)
    assert {type(v) for v in marks.values()} == {frozenset, int} and None not in marks.values()
    assert "ferry" not in repr(marks) and "sailing" not in repr(marks)


def test_other_conversations_do_not_share_and_the_store_is_bounded():
    """Fails where a note crosses into another conversation, or the store grows without end."""
    t = Talk().ask("one", sid="a")
    t.step(scrapbook="SCRAPBOOK:\nof a\n\n")
    b = Talk()
    b.ctx = t.ctx
    assert "of a" not in json.dumps(b.ask("one", sid="b").step())
    for n in range(T.CARRIED_SESSIONS + 5):
        T.carry_out(t.ctx, f"x{n}", {"placed": True, "blocks": []})
    assert len(t.ctx._carried_notes) == T.CARRIED_SESSIONS


# ── the switch ────────────────────────────────────────────────────────────── #

@pytest.mark.parametrize("v,want", [(None, True), ("", True), ("1", True), ("0", False), ("off", False)])
def test_the_switch(monkeypatch, v, want):
    """Fails where the notes stay although the owner set 0."""
    monkeypatch.delenv(T.KEEP_ENV, raising=False)
    if v is not None:
        monkeypatch.setenv(T.KEEP_ENV, v)
    assert T.keep_on() is want


def test_switched_off_the_messages_are_the_bytes_of_before():
    """Fails where the old layout changed by one byte. The digest is of commit 42ea4cba (2026-12-29), five steps."""
    h = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "an earlier question"},
         {"role": "assistant", "content": "an answer"}, {"role": "user", "content": "make the report"}]
    a, out = {}, []
    for n in range(1, 6):
        s = {"request_context": "CONTEXT:\n\n", "rc_memory": "### MEMORY\nfact\n\n", "time": CLOCK.format(n),
             "scrapbook": "SCRAPBOOK:\n" + ("note\n" * (n // 3)),
             "task_state": f"### TASK STATE\nTool calls so far: {n}\n\n" if n > 1 else ""}
        if n > 3:
            s["briefing:p"] = "### CURRENT PROJECT\n" + "line\n" * 600 + f"DONE {n}\n"
        out.append(GhostAgent._compose_injection([dict(m) for m in h], "STABLE", "".join(s.values()), True,
                                                 pending_request="make the report", sections=s, anchor=a,
                                                 stable_label=True))
        h += [{"role": "assistant", "content": f"call {n}"}, {"role": "tool", "content": f"result {n}"}]
    assert hashlib.sha256(json.dumps(out, ensure_ascii=False).encode()).hexdigest() == \
        "e38fe3450c020f5b43d30865a0f3230fc881e554ebc7f87689b12c525d3148a7"


# ── through the real route ────────────────────────────────────────────────── #

@pytest.fixture
def live(monkeypatch):
    for k in ("GHOST_PIN_TOOL_SCHEMAS", "GHOST_STATE_ANCHOR", "GHOST_CONV_KEEP", "GHOST_HEAD_SAVES", "GHOST_KEEP_THINKING"):
        monkeypatch.setenv(k, "1")
    monkeypatch.setenv("GHOST_QUEUED_MESSAGES", "1")
    monkeypatch.delenv(T.KEEP_ENV, raising=False)


async def _ask(E, words, rid, script, headers=None, sid="sx"):
    n = len(E.llm.payloads)
    E.llm.script = script
    await E.req(rid=rid, headers=headers,
                body={"messages": [{"role": "user", "content": words}], "stream": True, "session_id": sid}).task
    await E.settled()
    return [p["messages"] for p in E.llm.payloads[n:]]


def _env(tmp_path):
    E = Env(tmp_path, [])
    E.ctx.profile_memory = E.ctx.fact_ledger = E.ctx.experience_memory = None

    async def ran(**k):
        return "EXIT CODE: 0\nsda 3 ms, sdb 90 ms"
    E.agent.available_tools = {"execute": ran}
    E.agent._rebuild_available_tools = lambda: None
    return E


def _steps(n):
    return [call("execute", {"command": f"iostat -x {i}"}, f"c{i}") for i in range(n)] + [text("sdb is the slow one.")]


def test_through_the_route_every_call_begins_with_the_one_before(tmp_path, live):
    """Fails where the loop hands the notes a text that changes between two calls (a label, a row, a stamp)."""
    async def go():
        E = _env(tmp_path)
        one = await _ask(E, "which disk is slow?", "r1", _steps(3))
        two = await _ask(E, "and how slow is it?", "r2", _steps(2))
        three = await _ask(E, "thanks", "r3", [text("Glad to help.")])
        assert (len(one), len(two), len(three)) == (4, 3, 1)
        for calls in (one, two):
            for a, b in zip(calls, calls[1:]):
                assert b[:len(a)] == a
        assert two[0][:len(one[0])] == one[0] and three[0][:len(two[0])] == two[0]
        assert 'PENDING REQUEST: "thanks"' in three[0][-1]["content"]
        # nothing of it is in what is stored, or in the record of the turn
        assert OPEN not in json.dumps(E.store()) and OPEN not in json.dumps(E.rows())
        assert [r for r, _c in E.store()] == ["user", "assistant"] * 3
    asyncio.run(go())


def test_through_the_route_switched_off_only_the_first_note_is_kept(tmp_path, live, monkeypatch):
    """Fails where 0 still carries a note, or leaves the last message off."""
    monkeypatch.setenv(T.KEEP_ENV, "0")

    async def go():
        E = _env(tmp_path)
        one = await _ask(E, "which disk is slow?", "r1", _steps(3))
        two = await _ask(E, "thanks", "r2", [text("Glad to help.")])
        assert all(m[-1]["content"].startswith(OPEN) for m in one + two)
        assert len(notes(one[-1])) <= 3 and len(notes(two[0])) == 1
        assert A._CONVERSATION_START_LABEL in one[0][1]["content"]
    asyncio.run(go())


def test_a_member_in_the_same_conversation_sees_no_note_of_the_owner(tmp_path, live):
    """Fails where the owner's notes (memory, rules, mood) are put back into a member's prompt, or a member's into
    the owner's."""
    async def go():
        E = _env(tmp_path)
        E.ctx.scratchpad.set("pin", "the owner's private note")
        first = await _ask(E, "which disk is slow?", "r1", [text("sdb")])
        assert "the owner's private note" in json.dumps(first)
        member = await _ask(E, "which disk is slow?", "r2", [text("sdb")], headers=MEMBER)
        assert member and "the owner's private note" not in json.dumps(member)
        assert set(E.ctx._carried_notes) == {"sx"}
        again = E.ctx._carried_notes["sx"][1]
        assert [n[2] for n in again] == [first[0][-1]["content"]]
    asyncio.run(go())


@pytest.mark.parametrize("what", ["member", "public", "screen", "simulated"])
def test_who_is_never_carried(monkeypatch, what):
    """Fails where a member, a channel, a screen question or a simulated run leaves notes in a conversation."""
    ag = GhostAgent.__new__(GhostAgent)
    ag.context = types.SimpleNamespace()
    assert ag._carried_notes_session({"session_id": "s"}) == "s" and ag._carried_notes_session(None) == ""
    if what == "simulated":
        from ghost_agent.core.isolation import SIMULATED_ATTR
        setattr(ag.context, SIMULATED_ATTR, True)
    else:
        monkeypatch.setattr(A, {"member": "requester_is_member", "public": "reply_is_public",
                                "screen": "is_screen_turn"}[what], lambda: True)
    assert ag._carried_notes_session({"session_id": "s"}) == ""


def test_through_the_route_what_is_removed_between_two_questions_leaves_the_prompt(tmp_path, live):
    """Fails where the loop compares nothing, or reads the stores only after it recalled from them."""
    async def go():
        E = _env(tmp_path)
        E.ctx.scratchpad.set("pin", MARK)
        first = await _ask(E, "which disk is slow?", "r1", [text("sdb")])
        assert MARK in json.dumps(first)
        kept = await _ask(E, "and now?", "r2", [text("sdb")])
        assert kept[0][:len(first[0])] == first[0]
        E.ctx.scratchpad.delete("pin")
        assert MARK not in json.dumps(await _ask(E, "thanks", "r3", [text("ok")]))
    asyncio.run(go())


def test_a_fact_corrected_while_the_question_was_being_built_leaves_with_the_next_one(tmp_path, live, monkeypatch):
    """Fails where the stores are read after the recall: the background work of the answer before corrects a fact right
    behind it, the note has the old one, and nothing ever notices."""
    from ghost_agent.core.bus import MemoryBus
    from ghost_agent.memory.graph import GraphMemory

    async def go():
        E = _env(tmp_path)
        (tmp_path / "g").mkdir()
        g = E.ctx.graph_memory = GraphMemory(tmp_path / "g")
        g.add_triplets([{"subject": "markos", "predicate": "SAILS", "object": "blue ferry"}])

        async def recall(self, query, **k):
            if not g.count_edges():
                return ""
            g.delete_edge("markos", "SAILS", "blue ferry")
            return f"### MEMORY\n{MARK}\n"
        monkeypatch.setattr(MemoryBus, "hydrate_context", recall)
        assert MARK in json.dumps(await _ask(E, "what does Markos sail?", "r1", [text("a ferry")]))
        assert MARK not in json.dumps(await _ask(E, "which disk is slow?", "r2", [text("sdb")]))
    asyncio.run(go())


def test_a_message_added_before_the_first_call_is_named(tmp_path, live, monkeypatch):
    """Fails where the first note of a new question says "Answer this one." and leaves out what was added to it: the
    later notes do not name it either, it counts as said."""
    from ghost_agent.core.turns import get_turn_registry

    async def go():
        E = _env(tmp_path)
        await _ask(E, "hello", "r1", [text("Hi.")])
        cls, given = type(get_turn_registry(E.agent)), []
        real = cls.drain

        def drain(self, rid):
            if rid == "r2" and not given:
                given.append(1)
                return [{"text": "in English please", "ts": 0}]
            return real(self, rid)
        monkeypatch.setattr(cls, "drain", drain)
        last = (await _ask(E, "write the report", "r2", [text("Done.")]))[0][-1]["content"]
        assert 'PENDING REQUEST: "write the report"' in last and "The user also sent 1 message" in last
        assert "Answer the request and those messages." in last and "Answer this one." not in last
    asyncio.run(go())


def test_a_deleted_conversation_leaves_no_notes(tmp_path):
    """Fails where /clear or a delete goes on under the same id with the notes of before."""
    from ghost_agent.api.routes import _forget_conversation
    E = Env(tmp_path, [])
    T.carry_out(E.ctx, "sx", {"placed": True, "blocks": [(1, "x", "a note", {})]})
    _forget_conversation(E.ctx, "sx")
    assert "sx" not in E.ctx._carried_notes


# ── what the second reader's mutants showed to be unguarded ───────────────── #

def test_the_reminder_names_the_added_messages_too(monkeypatch):
    """Fails where a request quoted again far from its first quote leaves out what the user added to it."""
    monkeypatch.setattr(QM, "added_line", lambda *a, **k: " They added: \"in English\".")
    t = Talk().ask("write the report")
    t.step()
    t.ran("x" * (T.REMIND_CHARS + 1))
    last = t.step()[-1]["content"]
    assert 'The request is still "write the report". They added: "in English".' in last


def test_a_new_question_starts_with_less_than_a_running_request_may_reach():
    """Fails where both have the one limit: a conversation then goes on with 15 % of the window in old notes."""
    t = Talk(room=400_000)                        # 20,000 for a new question, 60,000 for a running one
    t.ask("one").step(scrapbook="SCRAPBOOK:\n" + "a" * 25_000 + "\n\n")
    t.ran()
    assert len(notes(t.step(scrapbook="SCRAPBOOK:\nb\n\n"))) == 2, "inside the request it stays"
    t.answer()
    assert len(notes(t.ask("two").step())) == 1


def test_a_new_question_does_not_say_of_a_section_it_shows_that_it_is_not_repeated():
    """Fails where the list of what still stands also names what the same note has just sent."""
    t = Talk()
    t.ask("one").step()
    t.answer()
    last = t.ask("two").step(scrapbook="SCRAPBOOK:\nnew\n\n")[-1]["content"]
    line = next(ln for ln in last.splitlines() if ln.startswith("(Not repeated here"))
    assert "OWNER RULES" in line and "SCRAPBOOK" not in line and "SCRAPBOOK:\nnew" in last


def test_a_new_question_always_has_the_clock(monkeypatch):
    """Fails where the clock comes only with other news or after five minutes: the question asked next reads the time
    of the one before it."""
    now = [1000.0]
    monkeypatch.setattr(T.time, "monotonic", lambda: now[0])
    t = Talk()
    t.ask("one").step()
    t.answer()
    now[0] += 60
    assert "CURRENT TIME: 10:01" in t.ask("what time is it?").step(time=CLOCK.format(1))[-1]["content"]


def test_the_same_words_in_another_role_are_another_text():
    """Fails where a note is put back behind a message that says the same but comes from someone else."""
    a, b = [{"role": r, "content": "yes"} for r in ("user", "assistant")]
    assert T._prints([a])[1] != T._prints([b])[1] and T._prints([a])[1] == T._prints([dict(a)])[1]
