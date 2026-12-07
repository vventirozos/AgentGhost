"""§4WN — episode writer and recovery lookup (review of 40 live episodes).

C1 a turn a loop breaker closed / the budget, deadline or an abort cut was
   stored as success; C2 the past-recovery lookup never matched a real error;
C3 the outcome kept only its first 1000 characters (the status at the end was
   lost); C4 a go-ahead trigger had no topic; C5 "recovered after failures"
   ignored order; C6 tool arguments were never stored; C7 a hidden owner
   value (the home address) was stored verbatim.

Fictional owner data only.
"""
from __future__ import annotations

import json
import sqlite3
from unittest.mock import MagicMock

import pytest

from ghost_agent.memory.episodes import EpisodicMemory, clip_head_tail
from tests.helpers import make_agent, make_context


ADDRESS = "Kaledonias 83, Kalopetres 10101, Athens"


def _agent(em=None):
    em = em if em is not None else MagicMock(record_episode=MagicMock(return_value=1))
    ctx = make_context(episodic_memory=em)
    return make_agent(ctx), em


def _kw(em):
    assert em.record_episode.called, "no episode recorded"
    return em.record_episode.call_args.kwargs


class FakeVector:
    """Just enough of VectorMemory for the episode twin: `add` dedups on the
    text, `collection.get` returns what was added."""

    def __init__(self):
        self.rows = {}          # text -> metadata
        self.adds = []
        self.collection = MagicMock()
        self.collection.get = self._get

    def add(self, text, meta):
        self.adds.append(text)
        self.rows.setdefault(text, dict(meta))

    def _get(self, where=None, include=None):
        items = list(self.rows.items())
        return {"ids": [f"id{i}" for i in range(len(items))],
                "metadatas": [m for _t, m in items],
                "documents": [t for t, _m in items]}

    def stored_type(self, text):
        m = self.rows.get(text)
        return (m or {}).get("type")


class FakeProfile:
    """A profile whose `root.address` is on request (hidden)."""

    def __init__(self, data=None, fail=False):
        self._data = data if data is not None else {
            "root": {"name": "Elena Markou", "address": ADDRESS, "city": "Athens"}}
        self._fail = fail

    def load(self):
        if self._fail:
            raise OSError("profile unreadable")
        return self._data

    def is_on_demand(self, cat, key, value=None):
        return str(key) == "address"


# ── C1 ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_c1_a_turn_the_loop_breaker_closed_is_not_a_success():
    """The breaker stamps the request; the old label never read the stamp."""
    from ghost_agent.core.agent import stamp_loop_breaker
    agent, em = _agent()
    # the same turn WITHOUT the stamp is a success with no end reason
    await agent._record_episode_safe(
        "summarise the Patras weather files", [{"name": "file_system", "content": "three files"}],
        "Here is what I found so far.", req_id="req-c1a")
    assert _kw(em)["success"] is True and "ended:" not in _kw(em)["context"]
    stamp_loop_breaker(agent.context, "req-c1a", "cross_turn")
    await agent._record_episode_safe(
        "summarise the Patras weather files", [{"name": "file_system", "content": "three files"}],
        "Here is what I found so far.", req_id="req-c1a")
    kw = _kw(em)
    assert kw["success"] is False
    assert "ended: closed by a loop breaker (cross_turn)" in kw["context"]


@pytest.mark.asyncio
async def test_c1_a_turn_the_budget_cut_is_not_a_success():
    from ghost_agent.core.agent import _note_turn_cut
    agent, em = _agent()
    _note_turn_cut(agent.context, "req-c1b", "the turn budget")
    await agent._record_episode_safe(
        "port the Athens scraper", [{"name": "execute", "content": "ok"}],
        "Progress report: the parser is half done.", req_id="req-c1b")
    kw = _kw(em)
    assert kw["success"] is False
    assert "cut: the turn budget" in kw["context"]


@pytest.mark.asyncio
async def test_c1_the_streamed_sites_named_stop_is_not_a_success():
    """The streamed path has no verdict; the forced-final breaker's reason
    (or a cut stream) is passed by the call site."""
    agent, em = _agent()
    await agent._record_episode_safe(
        "find Bruno's flight", [{"name": "browser", "content": "page"}],
        "The flight leaves at 10:40.", req_id="req-c1c",
        stop_reason="the same action kept repeating without progress")
    kw = _kw(em)
    assert kw["success"] is False
    assert "stopped: the same action kept repeating" in kw["context"]


def test_c1_relabel_still_works_and_keeps_the_outcome_tail(tmp_path):
    """mark_outcome used `substr(note || outcome, 1, 1000)`, which cut the
    tail the writer now keeps."""
    em = EpisodicMemory(tmp_path)
    long_reply = "A" * 2000 + " FINAL STATUS: I stopped mid-way."
    em.record_episode(trigger="do the Kosmas report", outcome=long_reply, success=True, req_id="rq1")
    assert em.mark_outcome("rq1", False, "refuted after the reply") == 1
    ep = em.get_episode(1)
    assert ep["outcome_success"] == 0
    assert ep["outcome"].startswith("[refuted after the reply] ")
    assert ep["outcome"].endswith("I stopped mid-way.")


# ── C2 ──────────────────────────────────────────────────────────────────────







# ── C3 ──────────────────────────────────────────────────────────────────────

def test_c3_head_and_tail_within_the_budget():
    text = "H" * 700 + "M" * 3000 + "I stopped mid-way: two files are still missing."
    out = clip_head_tail(text)
    assert len(out) == 1000
    assert out.startswith("H" * 600) and "…" in out
    assert out.endswith("I stopped mid-way: two files are still missing.")
    assert clip_head_tail("short") == "short"


@pytest.mark.asyncio
async def test_c3_the_writer_stores_the_end_of_a_long_reply(tmp_path):
    em = EpisodicMemory(tmp_path)
    agent, _ = _agent(em)
    reply = "Step log. " * 300 + "STATUS: I stopped mid-way; the export did not run."
    await agent._record_episode_safe(
        "export the Markos invoices", [{"name": "execute", "content": "ok"}], reply)
    ep = em.get_episode(1)
    assert len(ep["outcome"]) <= 1000
    assert ep["outcome"].endswith("the export did not run.")


# ── C4 ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_c4_a_go_ahead_takes_the_previous_owner_messages_topic():
    agent, em = _agent()
    history = [
        {"role": "system", "content": "You are Ghost."},
        {"role": "user", "content": "Build the weather dashboard for Patras with hourly charts"},
        {"role": "assistant", "content": "Plan: three steps. Shall I start?"},
        {"role": "user", "content": "go ahead"},
        {"role": "user", "content": "SYSTEM ALERT: a steer the loop added"},
    ]
    await agent._record_episode_safe(
        "go ahead", [{"name": "execute", "content": "ok"}], "Done: the dashboard runs.",
        history=history)
    kw = _kw(em)
    assert kw["trigger"] == "go ahead"                       # stored unchanged
    assert "weather" in kw["topic"] and "dashboard" in kw["topic"] and "Patras" in kw["topic"]


@pytest.mark.asyncio
async def test_c4_a_trigger_with_its_own_topic_gets_none():
    agent, em = _agent()
    history = [{"role": "user", "content": "Build the weather dashboard for Patras"},
               {"role": "user", "content": "Now write the Kosmas birthday invitation letter"}]
    await agent._record_episode_safe(
        "Now write the Kosmas birthday invitation letter", [{"name": "execute", "content": "ok"}],
        "Written.", history=history)
    assert _kw(em)["topic"] == ""


def test_c4_the_twin_carries_the_topic_and_the_reconcile_agrees(tmp_path):
    em = EpisodicMemory(tmp_path)
    vec = FakeVector()
    em.record_episode(trigger="go ahead", outcome="ok", success=True,
                      topic="weather dashboard Patras", vector_memory=vec)
    assert vec.adds == ["weather dashboard Patras — go ahead"]
    # the boot reconcile rebuilds the SAME text: no drift, no re-ingest
    assert em.reconcile_vector_index(vec) == 0
    assert vec.adds == ["weather dashboard Patras — go ahead"]
    # the substring fallback finds it by its topic
    hits = em.search_similar("patras weather dashboard", vector_memory=None, credit=False)
    assert [h["trigger"] for h in hits] == ["go ahead"]


def test_c4_a_lost_twin_with_a_topic_is_reingested_with_it(tmp_path):
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="proceed", outcome="ok", success=True, topic="Kosmas invoice export")
    vec = FakeVector()
    assert em.reconcile_vector_index(vec) == 1
    assert vec.adds == ["Kosmas invoice export — proceed"]
    assert em.reconcile_vector_index(vec) == 0


# ── C5 ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_c5_no_recovery_note_when_nothing_succeeded_after_the_failure():
    agent, em = _agent()
    await agent._record_episode_safe(
        "check the Athens logs",
        [{"name": "file_system", "content": "listing"},
         {"name": "execute", "content": "Error: Traceback (most recent call last): boom"}],
        "The logs show two warnings.", verifier_verdict="passed")
    kw = _kw(em)
    assert kw["success"] is True
    assert "recovered after failures" not in kw["context"]
    # …and it IS written when a success follows the failure
    await agent._record_episode_safe(
        "check the Athens logs",
        [{"name": "execute", "content": "Error: Traceback (most recent call last): boom"},
         {"name": "file_system", "content": "listing"}],
        "The logs show two warnings.", verifier_verdict="passed")
    assert "recovered after failures in: execute" in _kw(em)["context"]


# ── C6 ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_c6_the_call_arguments_are_stored_short(tmp_path):
    from ghost_agent.tools.outcome import ToolOutcome
    em = EpisodicMemory(tmp_path)
    agent, _ = _agent(em)
    row = {"name": "file_system", "content": ToolOutcome(
        "written", call_args={"operation": "write", "path": "/workspace/petros_notes.txt",
                              "content": "x" * 5000})}
    await agent._record_episode_safe("save Petros notes", [row], "Saved.")
    stored = em.get_episode(1)["actions"][0]["tool_args"]
    assert "petros_notes.txt" in stored and "write" in stored
    assert len(stored) <= 200


# ── C7 ──────────────────────────────────────────────────────────────────────

def test_c7_the_hidden_address_is_replaced_in_every_stored_text(tmp_path):
    em = EpisodicMemory(tmp_path)
    em.record_episode(
        trigger=f"send the parcel to {ADDRESS}",
        actions=[{"tool": "browser", "args": {"to": "Kaledonias 83"},
                  "result": "courier form filled for Kaledonias 83, 10101", "success": True}],
        outcome=f"Booked the courier to {ADDRESS}. Markos will sign.",
        context="errors: none", success=True, profile_memory=FakeProfile())
    ep = em.get_episode(1)
    blob = " ".join([ep["trigger"], ep["outcome"], ep["context"],
                     ep["actions"][0]["tool_args"], ep["actions"][0]["result"]])
    assert "Kaledonias" not in blob and "10101" not in blob
    assert "[home address]" in ep["trigger"] and "[home address]" in ep["outcome"]
    assert "[home address]" in ep["actions"][0]["tool_args"]
    assert "Markos will sign" in ep["outcome"]


def test_c7_no_profile_writes_as_before_an_unreadable_one_fails_closed(tmp_path):
    """No profile: nothing is hidden. r4: an UNREADABLE profile masks anything
    street-like (it failed open and stored the address)."""
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="note the Patras office hours", outcome="Open 9-17.",
                      success=True, profile_memory=FakeProfile(fail=True))
    em.record_episode(trigger="note the Athens office hours", outcome="Open 8-16.", success=True)
    with sqlite3.connect(tmp_path / "episodic_memory.db") as c:
        rows = c.execute("SELECT trigger, outcome FROM episodes ORDER BY id").fetchall()
    assert rows[0][0] == "note the Patras office hours" and "9-17" not in rows[0][1]
    assert rows[1] == ("note the Athens office hours", "Open 8-16.")


# ── r2 regression tests ─────────────────────────────────────────────────────

def test_r2_forget_sees_the_episode_topic(tmp_path):
    """r2 world: C4 stores the previous owner message's words in `topic` and
    in the vector twin, but the forget scan never read `topic` — "forget
    Elena" reported 0 and left her name in the row and its twin."""
    import tempfile
    from pathlib import Path
    from ghost_agent.memory.vector import VectorMemory
    vm = VectorMemory(Path(tempfile.mkdtemp(dir=tmp_path)), "http://mock-url")
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="go ahead", outcome="Done.", success=True,
                      topic="Elena birthday party plan", vector_memory=vm)
    em.record_episode(trigger="note the Patras office hours", outcome="Open 9-17.", success=True,
                      vector_memory=vm)

    def twins():
        got = vm.collection.get(where={"type": "episode"}, include=["documents"])
        return sorted(got["documents"])
    assert "Elena birthday party plan — go ahead" in twins()
    assert em.count_mentions("Elena") == 1
    assert em.forget_mentions("Elena", vector_memory=vm) == 1
    assert em.count_mentions("Elena") == 0
    assert twins() == ["note the Patras office hours"]


# ── C2 r2: the recovery lookup ──────────────────────────────────────────────









# ── C7 r2 ───────────────────────────────────────────────────────────────────

def _nodes(g, *names):
    """r7: the rejected-pair list records only names that are graph nodes."""
    for n in names:
        g.add_triplets([{"subject": n, "predicate": "LIKES", "object": "athens"}], raw=True)


def _real_profile(tmp_path):
    from ghost_agent.memory.profile import ProfileMemory
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "address", "Kaledonias 83, Kalopetres 10101")
    assert pm.is_on_demand("root", "address")
    return pm


def test_c7_r2_an_address_on_its_own_line_in_tool_args_is_masked(tmp_path):
    """r2 world: the arguments were scrubbed AFTER JSON encoding — an address
    on its own line became "\\nKaledonias" and the escape's "n" defeated the
    patterns' word boundary, so the address was stored."""
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    em.record_episode(
        trigger="print a parcel label",
        actions=[{"tool": "file_system",
                  "args": {"path": "label.txt", "content": "Elena\nKaledonias\n83"},
                  "result": "written", "success": True}],
        outcome="Printed.", success=True, profile_memory=pm)
    stored = em.get_episode(1)["actions"][0]["tool_args"]
    assert "label.txt" in stored
    assert "Kaledonias" not in stored


def test_c7_r2_an_owner_correction_finds_an_episode_with_a_hidden_value(tmp_path):
    """r2 world: the stored trigger had the address masked, mark_outcome
    matched the raw trigger — an owner correction never found the episode."""
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="ship it to Kaledonias 83", outcome="Shipped.", success=True,
                      profile_memory=pm)
    assert "Kaledonias" not in em.get_episode(1)["trigger"]
    assert em.mark_outcome("", False, "the owner corrected this answer",
                           trigger="ship it to Kaledonias 83", profile_memory=pm) == 1
    assert em.get_episode(1)["outcome_success"] == 0


# ── r3 ──────────────────────────────────────────────────────────────────────

def test_r3_a_go_ahead_topic_is_built_from_the_masked_message(tmp_path):
    """r3 world: the topic kept only the words ("Kaledonias Kalopetres" — number and
    postcode dropped), which no address pattern matched, and the street and town were
    stored in the row and its vector twin."""
    from ghost_agent.core.episode_facts import prior_owner_topic
    from ghost_agent.memory.episodes import _hidden_scrubber
    pm = _real_profile(tmp_path)
    hist = [{"role": "user", "content": "Order a taxi from Kaledonias 83, Kalopetres 10101 to the airport tomorrow"},
            {"role": "assistant", "content": "Shall I?"},
            {"role": "user", "content": "yes go ahead"}]
    topic = prior_owner_topic(hist, "yes go ahead", scrub=_hidden_scrubber(pm))
    assert "airport" in topic.lower()
    assert "kaledonias" not in topic.lower() and "kalopetres" not in topic.lower()


def test_r3_nested_arguments_are_masked(tmp_path):
    """r3 world: arguments two levels down were JSON-encoded BEFORE the per-value mask;
    the escaped newline before the street defeated it."""
    from ghost_agent.core.episode_facts import episode_call_args
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    args = episode_call_args({"args": {"operation": "write",
                                       "rows": [{"query": "Elena\nKaledonias 83\nKalopetres 10101"}]}})
    em.record_episode(trigger="post the invitations", outcome="Done.", success=True, profile_memory=pm,
                      actions=[{"tool": "file_system", "args": args, "result": "ok"}])
    with sqlite3.connect(em.db_path) as c:
        stored = c.execute("SELECT tool_args FROM episode_actions").fetchone()[0]
    assert "Kaledonias" not in stored, stored


def test_r3_an_argument_key_holding_the_address_is_masked(tmp_path):
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="label", outcome="Done.", success=True, profile_memory=pm,
                      actions=[{"tool": "file_system", "args": {"Kaledonias 83, Kalopetres 10101": "x"},
                                "result": "ok"}])
    with sqlite3.connect(em.db_path) as c:
        assert "Kaledonias" not in c.execute("SELECT tool_args FROM episode_actions").fetchone()[0]


def test_r3_an_owner_correction_finds_a_long_trigger_with_a_hidden_value(tmp_path):
    """r3 world: the writer masks the first 500 characters; `mark_outcome` masked the
    WHOLE text and then cut — the shorter placeholder pulled later characters into the
    window, and a 655-character trigger was never found."""
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    long_trigger = "ship the parcel to Kaledonias 83, Kalopetres 10101 and " + "then check the tracking page " * 22
    # r4: the caller passes the whole text; the store masks and THEN cuts
    em.record_episode(trigger=long_trigger, outcome="Shipped.", success=True, profile_memory=pm)
    assert em.mark_outcome("", False, "the owner corrected this answer",
                           trigger=long_trigger, profile_memory=pm) == 1


# ── r4 ──────────────────────────────────────────────────────────────────────

def test_r4_an_address_inside_json_text_is_masked(tmp_path):
    """r4 world: a tool's JSON result wrote the newline before the street as "\\n";
    its "n" defeated every pattern's word boundary and the address was stored."""
    import json
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    res = json.dumps({"addr": "Elena Markou\nKaledonias 83, Kalopetres 10101"})
    em.record_episode(trigger="look up the delivery", outcome="ok\\nKaledonias 83", success=True,
                      profile_memory=pm, actions=[{"tool": "file_system", "args": {}, "result": res}])
    with sqlite3.connect(em.db_path) as c:
        stored = c.execute("SELECT result FROM episode_actions").fetchone()[0]
        out = c.execute("SELECT outcome FROM episodes").fetchone()[0]
    assert "Kaledonias" not in stored and "Kaledonias" not in out, (stored, out)


def test_r4_an_unreadable_profile_masks_street_like_text(tmp_path):
    """r4 world: with a corrupt profile the writer FAILED OPEN and stored the address,
    while recall and expand fail closed."""
    (tmp_path / "user_profile.json").write_text("{not json")
    from ghost_agent.memory.profile import ProfileMemory
    pm = ProfileMemory(tmp_path)
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="send to Kaledonias 83, Kalopetres 10101", outcome="sent to Kaledonias 83",
                      success=True, profile_memory=pm)
    ep = em.get_episode(1)
    assert "Kaledonias 83" not in ep["trigger"] and "Kaledonias 83" not in ep["outcome"], ep




def test_r4_forget_and_wipe_reach_the_rejected_merge_pairs(tmp_path):
    """r4 world: `graph_merge_rejected.json` kept node names that forget_entity and
    wipe_all never touched."""
    from ghost_agent.memory.graph import GraphMemory
    g = GraphMemory(tmp_path)
    _nodes(g, "elena", "elenas", "kedros", "kedro")
    g.record_rejected_merge_pairs([("elena", "elenas"), ("kedros", "kedro")])
    g.forget_entity("elena")
    assert g.load_rejected_merge_pairs() == {("kedro", "kedros")}
    g.wipe_all()
    assert g.load_rejected_merge_pairs() == set()


# ── r5 ──────────────────────────────────────────────────────────────────────



def test_r5_plain_and_url_encoded_address_both_masked(tmp_path):
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="route", success=True, profile_memory=pm,
                      outcome="Route to Kaledonias 83, Kalopetres 10101: "
                              "https://maps.example/?q=Kaledonias+83%2C+Kalopetres+10101")
    assert "Kaledonias" not in em.get_episode(1)["outcome"]


def test_r5_a_long_argument_is_masked_before_it_is_cut(tmp_path):
    """r5 world: each argument value was cut to 200 BEFORE the store's mask —
    "… Kaled" was stored."""
    from ghost_agent.core.episode_facts import _short
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    args = {"q": "y" * 187 + " Kaledonias 83, Kalopetres 10101"}
    em.record_episode(trigger="t", success=True, profile_memory=pm,
                      actions=[{"tool": "geo", "args": _short(args), "result": "ok", "success": True}])
    with sqlite3.connect(em.db_path) as c:
        stored = c.execute("SELECT tool_args FROM episode_actions").fetchone()[0]
    assert "Kaled" not in stored, stored


def test_r5_the_twin_gets_the_masked_lesson(tmp_path):
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    seen = []

    class _VM:
        def add(self, text, *a, **k):
            seen.append(text)

        def __getattr__(self, n):
            return lambda *a, **k: None
    em.record_episode(trigger="ship it", lesson="ship to Kaledonias 83, Kalopetres 10101", success=True,
                      profile_memory=pm, vector_memory=_VM())
    assert seen and not any("Kaledonias" in t for t in seen), seen


def test_r5_forget_drops_pairs_by_the_folded_name(tmp_path):
    from ghost_agent.memory.graph import GraphMemory
    g = GraphMemory(tmp_path)
    _nodes(g, "έλενα", "ελενη", "tesla model 3", "tesla model y", "kedros", "kedro")
    g.record_rejected_merge_pairs([("έλενα", "ελενη"), ("tesla model 3", "tesla model y"), ("kedros", "kedro")])
    g.forget_entity("ελενα")
    g.forget_entity("tesla")
    assert g.load_rejected_merge_pairs() == {("kedro", "kedros")}


# ── r6 ──────────────────────────────────────────────────────────────────────







@pytest.mark.parametrize("text", [
    '{"a": "label\\nKaledonias 83,\\nKalopetres 10101"}',
    "label\\r\\nKaledonias 83,\\r\\nKalopetres 10101",
    "Kaledonias&nbsp;83, Kalopetres&nbsp;10101",
])
def test_r6_an_encoded_address_is_masked_whole(tmp_path, text):
    """r6 world: the plain view was masked first, in pieces, so the decoded whole-value
    pattern never ran and the town (or the street) survived."""
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="t", outcome=text, success=True, profile_memory=pm)
    out = em.get_episode(1)["outcome"]
    assert "Kaledonias" not in out and "Kalopetres" not in out, out


def test_r6_url_encoded_text_is_not_re_encoded(tmp_path):
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="plot the sales chart then route ?daddr=Kaledonias+83%2C+Kalopetres+10101",
                      outcome="ok", success=True, profile_memory=pm)
    trg = em.get_episode(1)["trigger"]
    assert "plot the sales chart" in trg and "Kaledonias" not in trg, trg


def test_r6_text_with_no_hidden_value_is_unchanged(tmp_path):
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    code = 'print("a\\tb\\u00e9") ; x = a+b ; s = "%d items" % n ; html = "&amp;"'
    em.record_episode(trigger=code, outcome=code, success=True, profile_memory=pm)
    ep = em.get_episode(1)
    assert ep["trigger"] == code and ep["outcome"] == code


def test_r6_the_pair_cleanup_runs_under_the_graph_lock(tmp_path):
    """r6 world: the cleanup read and replaced the file without the lock the dream's
    record holds across its read+write — a forgotten name came back."""
    from ghost_agent.memory.graph import GraphMemory
    g = GraphMemory(tmp_path)
    _nodes(g, "elena", "elenas")
    g.record_rejected_merge_pairs([("elena", "elenas")])
    assert g.load_rejected_merge_pairs()
    owned = []
    real = g._drop_rejected_pairs_locked
    g._drop_rejected_pairs_locked = lambda *a: (owned.append(g._lock._is_owned()), real(*a))[1]
    g.forget_entity("elena")
    assert owned == [True]


# ── r7 ──────────────────────────────────────────────────────────────────────







def test_r7_an_emoji_escape_beside_a_hidden_value_keeps_the_episode(tmp_path):
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="t", outcome='{"a": "\\ud83d\\ude00 Kaledonias 83, Kalopetres 10101"}',
                      success=True, profile_memory=pm)
    ep = em.get_episode(1)
    assert ep and "Kaledonias" not in ep["outcome"]


def test_r7_a_name_forgotten_during_the_worker_call_is_not_written_back(tmp_path):
    from ghost_agent.memory.graph import GraphMemory
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "elena", "predicate": "LIKES", "object": "kedros"}], raw=True)
    g.add_triplets([{"subject": "elenas", "predicate": "LIKES", "object": "papyros"}], raw=True)
    g.forget_entity("elena")
    g.record_rejected_merge_pairs([("elena", "elenas")])
    assert g.load_rejected_merge_pairs() == set()


def test_r9_forget_finds_a_name_after_an_escaped_newline_in_the_arguments(tmp_path):
    """r9 world: arguments are stored as JSON — "Dear guests,\\nElena …" — and the
    escape's "n" defeated forget's word boundary: 0 found, the name stayed."""
    from ghost_agent.core.episode_facts import episode_call_args
    em = EpisodicMemory(tmp_path)
    args = episode_call_args({"args": {"query": "Dear guests,\nElena and Markos invite you"}})
    assert args
    em.record_episode(trigger="write the invitation", success=True, outcome="done",
                      actions=[{"tool": "file_system", "args": args, "result": "written", "success": True}])
    assert em.count_mentions("Elena") == 1


# ── r10 ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("args,secret", [
    ({"action": "type", "selector": "#password", "text": "Tr0ub4dor&3xyz"}, "Tr0ub4dor"),
    ({"command": "sshpass -p 'S3cretPass!' ssh pi@kalopetres.lan"}, "S3cretPass"),
    ({"url": "https://api.example/x", "headers": {"Authorization": "Bearer abc.def.ghi"}}, "abc.def"),
    ({"api_key": "sk-123456"}, "sk-123456"),
    ({"command": "mysql -u root --password=hunter2 db"}, "hunter2"),
    # r11: the shapes the pattern guesser missed
    ({"code": 'requests.post(u, json={"password": "Hunter2xx"})'}, "Hunter2xx"),
    ({"command": "curl -u elena:Hunter2xx https://x"}, "Hunter2xx"),
    ({"steps": [{"action": "fill", "selector": "#pw", "text": "Hunter2xx"}]}, "Hunter2xx"),
    ({"auth": ["elena", "Hunter2xx"]}, "Hunter2xx"),
    ({"raw_body": "admin pass is Hunter2xx"}, "Hunter2xx"),
])
def test_r10_stored_arguments_keep_no_credentials(args, secret):
    """r10 world: the stored arguments (new in C6; the original stored {}) kept a password
    typed into a field and an inline `sshpass -p '…'` — `_redact` let them through."""
    from ghost_agent.core.episode_facts import episode_call_args
    got = json.dumps(episode_call_args({"args": args}))
    assert secret not in got, got


def test_r11_places_and_choices_are_kept_free_text_is_its_length():
    """r11: a fixed list of kept keys — what was done and where — instead of guessing
    credentials; numbers stay, free text (commands, typed text) is stored as its length."""
    from ghost_agent.core.episode_facts import episode_call_args
    a = {"operation": "write", "path": "/workspace/a.py", "command": "python3 -m pytest tests/",
         "max_tokens": 400, "limit": 5, "headless": True, "steps": [{"action": "click", "selector": "#go"}],
         "task_ids": ["t1"]}
    assert episode_call_args({"args": a}) == {
        "operation": "write", "path": "/workspace/a.py", "command": "<24 chars>",
        "max_tokens": "<number>", "limit": 5, "headless": True,
        "steps": [{"action": "click", "selector": "#go"}], "task_ids": ["t1"]}
    # r12: a PIN typed as a number is not kept
    assert "482913" not in json.dumps(episode_call_args({"args": {"actions": [
        {"action": "type", "selector": "#pin", "text": 482913}]}}))


# ── battery survivors ───────────────────────────────────────────────────────

def test_battery_the_failure_cap_labels_the_turn_cut():
    """C3: the dispatch failure cap took the turn — the episode is a cut, not a success."""
    from types import SimpleNamespace
    from ghost_agent.core import turn_facts as _tf
    from ghost_agent.core.episode_facts import episode_hard_end
    ctx = SimpleNamespace()
    assert not episode_hard_end(ctx, "r9", "a good answer", "")
    _tf.record(ctx, "r9", failure_cap_hit=True)
    assert episode_hard_end(ctx, "r9", "a good answer", "") == "cut: the failure cap"


def test_battery_a_long_action_result_keeps_its_tail(tmp_path):
    """C12b: an action result is stored as head AND tail — the end of a long program
    output ("Traceback … Error") is what a later recall needs."""
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="run the tests", outcome="done", success=True,
                      actions=[{"tool": "execute", "args": {}, "result": "x" * 3000 + " TAILMARK_ERROR"}])
    with sqlite3.connect(em.db_path) as c:
        stored = c.execute("SELECT result FROM episode_actions").fetchone()[0]
    assert "TAILMARK_ERROR" in stored and len(stored) <= 1100, stored[-80:]


def test_battery_a_short_trigger_without_content_needs_a_topic():
    """C16: "do it now" is not matched by the go-ahead pattern but holds no
    content word — it needs the previous owner message's topic; a real short
    request does not."""
    from ghost_agent.core.episode_facts import trigger_needs_topic
    assert trigger_needs_topic("ok, now it") is True
    assert trigger_needs_topic("check the nginx logs") is False


def test_battery_the_lesson_is_masked(tmp_path):
    """C28: the lesson column carries the hidden address too."""
    pm = _real_profile(tmp_path)
    em = EpisodicMemory(tmp_path)
    em.record_episode(trigger="post the parcel", outcome="done", success=True, profile_memory=pm,
                      lesson="next time write Kaledonias 83, Kalopetres 10101 on the label", actions=[])
    with sqlite3.connect(em.db_path) as c:
        lesson = c.execute("SELECT lesson FROM episodes").fetchone()[0]
    assert "Kaledonias" not in lesson, lesson
