"""§4WM — memory-pipeline review 2026-12-06, the READ side: `recall` and hydration.

Each test names the world in which it fails (what the review measured). All
owner data here is fictional (Elena, her husband Markos, their son Kosmas, the
dog Bruno, "Kaledonias 83, Kalopetres 10101"). No embedder, no model, no
network: the vector store is a stand-in that returns the rows a test gives it;
the profile, the graph and the episode table are the real stores in a temp dir.
"""
import asyncio
from types import SimpleNamespace

import pytest

from ghost_agent.core.bus import MemoryBus
from ghost_agent.memory import egress as EG
from ghost_agent.memory import recall_rules as RR
from ghost_agent.memory.episodes import EpisodicMemory
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.tools import memory as mem
from ghost_agent.utils import provenance as PV
from ghost_agent.utils.logging import request_id_context

ADDRESS = "Kaledonias 83, Kalopetres 10101"
MARKER = "never put them in a web search"


class _Mem:
    """A vector store that returns what the test stored: `rows` for the main
    search, `identity` for the owner-row search."""

    def __init__(self, rows=(), identity=(), library=(), fail_identity=False):
        self.rows, self.identity, self.library = list(rows), list(identity), list(library)
        self.fail_identity, self.bumped = fail_identity, []

    def search_advanced(self, query, limit=10, where=None, record_retrievals=True):
        if where == {"type": "identity"}:
            if self.fail_identity:
                raise RuntimeError("index offline")
            return list(self.identity)
        return list(self.rows)

    def bump_retrievals(self, ids):
        self.bumped.extend(ids)

    def get_library(self):
        return list(self.library)


def _row(score, text, typ="auto", ts="2026-11-08T10:00:00Z", rid=None, **meta):
    return {"id": rid or f"{typ}-{score}-{len(text)}", "score": score, "text": text,
            "metadata": dict({"type": typ, "timestamp": ts}, **meta)}


def _profile(tmp_path, fields=None):
    pm = ProfileMemory(tmp_path)
    for (cat, key), value in (fields or {
            ("root", "name"): "Elena", ("root", "address"): ADDRESS, ("root", "location"): "Athens",
            ("root", "company"): "Orbitdata", ("relationships", "husband_name"): "Markos",
            ("relationships", "son_name"): "Kosmas", ("pet", "dog_name"): "Bruno",
            ("relationships", "markos_description"): "tall, grey beard, round glasses"}).items():
        pm.update(cat, key, value)
    return pm


def _recall(query, **kw):
    kw.setdefault("memory_system", _Mem())
    return str(asyncio.run(mem.tool_recall(query=query, **kw)))


@pytest.fixture
def owner_request():
    """A live owner request id (usage credit and provenance are per request)."""
    PV._reset_for_tests()
    tok = request_id_context.set("web-4wm-owner")
    yield "web-4wm-owner"
    request_id_context.reset(tok)
    PV._reset_for_tests()


# ── 1. a hidden field by name (C1, D1) ──────────────────────────────────────

@pytest.mark.parametrize("query", [
    "user home address", "owner address", "my address", "address on file",
    "what is the owner's home address?", "what is my home address?", "Where does the user live?",
    # §4WM r1 (F12): the owner's stored first name is an owner word; zip / house are address nouns
    "the user's postcode", "Elena's home address", "my zip code", "user's house number"])
# (§4WM r1: "home address" with no owner word, and "where should the courier deliver …", no
# longer open it — the "where … deliver" line opened it on "where do I deliver the final report?")
def test_a_query_that_names_the_hidden_address_gets_it(tmp_path, query):
    # world: only "what is my home address?" worked — 8 of 9 forms returned nothing, the
    # model followed the profile's own note ("recall them") and told the owner "no address on file"
    out = _recall(query, profile_memory=_profile(tmp_path))
    assert ADDRESS in out and MARKER in out, query


@pytest.mark.parametrize("query", [
    "postgres user home directory",            # 10-30 review r5: printed the street
    "github repository owner address",         # r5
    "owner email address of the domain", "what is the address of the Acropolis museum",
    "ip address of my server", "how do I address the user in an email", "street address format in Greece",
    "what is my email address?", "look up the weather for me", "where does the user see live logs"])
def test_a_query_that_names_something_else_does_not_open_the_address(tmp_path, query):
    out = _recall(query, profile_memory=_profile(tmp_path),
                  memory_system=_Mem(identity=[_row(0.40, "User location is Athens", "identity")]))
    assert "kaledonias" not in out.lower() and "grey beard" not in out, query


@pytest.mark.parametrize("query", ["what does Markos look like", "describe the user's husband",
                                   "user husband description", "Markos appearance"])
def test_a_hidden_description_is_named_by_its_person_and_a_describing_word(tmp_path, query):
    out = _recall(query, profile_memory=_profile(tmp_path))
    assert "grey beard" in out and MARKER in out and "kaledonias" not in out.lower(), query


def test_a_public_reply_still_gets_no_owner_memory(tmp_path, monkeypatch):
    # the by-name rule sits BEHIND the walls: a public-channel reply is refused before any read
    monkeypatch.setattr("ghost_agent.utils.logging.reply_is_public", lambda: True)
    out = _recall("user home address", profile_memory=_profile(tmp_path))
    assert "kaledonias" not in out.lower() and "PUBLIC channel" in out


def test_the_address_rule_alone():
    for q in ("user home address", "address on file", "owner address", "where does the user live"):
        assert RR.address_named(q), q
    for q in ("email address", "the address of the museum", "postgres user home directory", "address the issue"):
        assert not RR.address_named(q), q


# ── 2. removed fields (C2) ──────────────────────────────────────────────────

def _removed_world(tmp_path):
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "company"): "Orbitdata",
                             ("preferences", "daily_report_format"): "three bullet points"})
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_PREFERENCES_DAILY_REPORT_FORMAT",
                     "object": "three bullet points"},
                    {"subject": "user", "predicate": "HAS_COMPANY", "object": "orbitdata"},
                    {"subject": "user", "predicate": "HAS_CONDITION", "object": "asthma"}], raw=True)
    assert "Removed" in pm.delete("preferences", "daily_report_format")      # the profile alone: the mirrors stay
    return pm, g


def test_a_removed_field_is_not_recalled_through_its_mirrors(tmp_path):
    # world: the field was removed 15 minutes after it was written; its identity row and its
    # graph edge stayed, and recall listed it under THE OWNER'S STORED PROFILE FACTS
    pm, g = _removed_world(tmp_path)
    stale = _row(0.20, "User preferences_daily_report_format is three bullet points", "identity")
    ms = _Mem(rows=[stale], identity=[stale])
    for q in ("what is my daily report format?", "daily report format", "user daily report format"):
        out = _recall(q, profile_memory=pm, graph_memory=g, memory_system=ms)
        assert "three bullet points" not in out, q
    assert "No profile field matches this" in _recall("what is my daily report format?", profile_memory=pm,
                                                      graph_memory=g, memory_system=ms)


def test_a_removed_field_is_not_hydrated_and_a_graph_only_fact_still_is(tmp_path):
    pm, g = _removed_world(tmp_path)
    bus = MemoryBus(graph_memory=g, profile_memory=pm)
    assert "three bullet points" not in asyncio.run(bus.hydrate_context("what is my daily report format?"))
    # a graph-only owner fact never was a mirror: it has no profile field to disagree with
    assert "asthma" in asyncio.run(bus.hydrate_context("what health conditions do I have?"))
    assert "asthma" in _recall("what health conditions do I have?", profile_memory=pm, graph_memory=g)
    # and a mirror that still matches its field is served
    assert "orbitdata" in asyncio.run(bus.hydrate_context("what company do I work for?")).lower()


def test_a_mirror_that_holds_an_old_value_is_not_served(tmp_path):
    pm = _profile(tmp_path, {("root", "company"): "Orbitdata"})
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_COMPANY", "object": "oldcorp"},
                    {"subject": "user", "predicate": "HAS_COMPANY", "object": "orbitdata"}], raw=True)
    rows = [_row(0.30, "User company is Oldcorp", "identity"), _row(0.31, "User company is Orbitdata", "identity")]
    out = _recall("what company do I work for?", profile_memory=pm, graph_memory=g,
                  memory_system=_Mem(rows=rows, identity=rows))
    assert "Orbitdata" in out and "oldcorp" not in out.lower()
    idx = RR.owner_index(pm)
    assert idx.row_is_stale("User company is Oldcorp") and not idx.row_is_stale("User company is Orbitdata")
    assert idx.edge_is_stale("- (User) -[HAS_COMPANY]-> (oldcorp) (as of 2026-07-07)")
    assert not idx.edge_is_stale("- (User) -[HAS_CONDITION]-> (asthma)")


# ── 4. the address in loose memories (C4) ───────────────────────────────────

@pytest.mark.parametrize("typ", ["auto", "manual", "episode", "synthesis"])
def test_a_loose_row_holding_the_address_follows_the_hidden_fields_rule(tmp_path, typ):
    # world: two `auto` rows held the street address; "is it going to rain where I live?" and a
    # keyword query got it back under SOURCE: Unknown with no marker
    pm = _profile(tmp_path)
    ms = _Mem(rows=[_row(0.25, f"note about home: the address is {ADDRESS}", typ, episode_id=3)])
    assert "kaledonias" not in _recall("home network router settings", profile_memory=pm, memory_system=ms).lower()
    assert "kaledonias" not in _recall("is it going to rain tomorrow?", profile_memory=pm, memory_system=ms).lower()
    out = _recall("user home address", profile_memory=pm, memory_system=ms)
    assert out.count(ADDRESS) == 2 and "never put it in a web search" in out


def test_another_spelling_and_a_stated_street_are_caught_too(tmp_path):
    pm = _profile(tmp_path)
    ms = _Mem(rows=[_row(0.25, "parcel went to kaledonias str. 83 last week"),
                    _row(0.26, "the postcode there is 101 01")])
    out = _recall("parcel last week", profile_memory=pm, memory_system=ms)
    assert "kaledonias" not in out.lower() and "101 01" not in out
    # a field deleted since: no stored value to compare with, the row itself says "address"
    bare = _profile(tmp_path / "b", {("root", "name"): "Elena"}) if (tmp_path / "b").mkdir() is None else None
    ms2 = _Mem(rows=[_row(0.25, f"User's home address is {ADDRESS}")])
    assert "kaledonias" not in _recall("weekend plans", profile_memory=bare, memory_system=ms2).lower()
    assert ADDRESS in _recall("what is my home address?", profile_memory=bare, memory_system=ms2)
    # and a note that is merely street-shaped stays
    ms3 = _Mem(rows=[_row(0.25, "restart node 2 on port 15432")])
    assert "port 15432" in _recall("restart node", profile_memory=bare, memory_system=ms3)


# ── 5. labels (C5, C13, C14) ────────────────────────────────────────────────

def test_the_label_is_rank_and_margin_not_an_absolute_band():
    # world: "best match: HIGH" on most recalls — a HIGH label was right 27 times in 92
    clear = _recall("codename", memory_system=_Mem(rows=[_row(0.19, "codename is zephyr"), _row(0.33, "other")]))
    assert "closest match (distance 0.190; the next is 0.330)" in clear and "closest match: the first" in clear
    close = _recall("codename", memory_system=_Mem(rows=[_row(0.19, "codename is zephyr"), _row(0.21, "other one"),
                                                         _row(0.33, "third")]))
    assert close.count("one of several similar matches") == 2 and "further match (distance 0.330)" in close
    assert "several similar matches — none clearly the one" in close.splitlines()[0]
    one = _recall("codename", memory_system=_Mem(rows=[_row(0.30, "codename is zephyr")]))
    assert "only match (distance 0.300)" in one
    for out in (clear, close, one):
        assert "HIGH" not in out and "MEDIUM" not in out and "UNRELATED" not in out
    margin = mem.RECALL_CLEAR_MARGIN
    edge = _recall("codename", memory_system=_Mem(rows=[_row(0.20, "codename is zephyr"),
                                                        _row(0.20 + margin - 0.001, "other")]))
    assert "closest match (" not in edge


def test_the_bands_still_decide_what_is_kept_and_what_is_called_low():
    out = _recall("codename", memory_system=_Mem(rows=[_row(0.37, "a"), _row(0.44, "bb"), _row(0.45, "ccc")]))
    assert out.startswith("SYSTEM: Found 2 memories (best match: LOW") and "probably UNRELATED" in out
    assert "CONTENT: ccc" not in out                                   # the keep line (< 0.45) is unchanged
    assert _recall("codename", memory_system=_Mem(rows=[_row(0.46, "a")])).startswith(
        "SYSTEM OBSERVATION: Zero high-confidence memories found")


@pytest.mark.parametrize("score,shown,low", [(0.27999, "0.279", False), (0.28, "0.280", False),
                                              (0.35999, "0.359", False), (0.36, "0.360", True),
                                              (0.44999, "0.449", True)])
def test_the_printed_distance_cannot_disagree_with_its_label(score, shown, low):
    # world: "HIGH (distance 0.28)" and "MEDIUM (distance 0.28)" both printed
    out = _recall("codename", memory_system=_Mem(rows=[_row(0.10, "anchor row"), _row(score, "the row")]))
    line = next(ln for ln in out.split("CONTENT: anchor row")[1].splitlines() if ln.startswith("RELEVANCE:"))
    assert f"distance {shown}" in line and line.startswith("RELEVANCE: LOW") is low


def test_an_answer_from_the_profile_is_not_under_an_unrelated_header(tmp_path):
    # world: "what is my home address?" returned the address under "best match: LOW — these are
    # probably UNRELATED… do not present them as facts", then "facts below are not graded"
    out = _recall("what is my home address?", profile_memory=_profile(tmp_path),
                  memory_system=_Mem(rows=[_row(0.40, "pg_stat notes"), _row(0.42, "more notes")]))
    head = out.splitlines()[0]
    assert ADDRESS in out and "UNRELATED" not in out and "best match: LOW" not in out
    assert "first section" in head and "not graded by that match" in head
    assert out.index(ADDRESS) < out.index("### OTHER STORED MEMORIES (weak matches (LOW)") < out.index("pg_stat notes")
    # the evidence gate reads the result's own words: an answered recall is not "weak"
    from ghost_agent.core.evidence_gate import assess_turn_evidence
    assert not assess_turn_evidence([{"name": "recall", "content": out}]).fires
    weak = _recall("codename", memory_system=_Mem(rows=[_row(0.40, "pg_stat notes")]))
    assert assess_turn_evidence([{"name": "recall", "content": weak}]).fires


# ── 6. row type and date (C6, C11) ──────────────────────────────────────────

def test_every_row_says_what_it_is_and_when():
    rows = [_row(0.20, "User company is Orbitdata", "identity", ts="2026-07-07T09:00:00Z"),
            _row(0.25, "Elena likes the Patras ferry", "auto", ts="2026-11-08T10:00:00Z"),
            _row(0.26, "which ferry goes to Patras?", "episode", ts="2026-11-15T08:00:00Z", episode_id=7),
            _row(0.27, "no date on this one", "manual", ts="")]
    out = _recall("Patras ferry company", memory_system=_Mem(rows=rows))
    assert "SOURCE: PROFILE FACT (as of 2026-07-07)" in out
    assert "SOURCE: MEMORY NOTE (saved 2026-11-08)" in out and "SOURCE: MEMORY NOTE (undated)" in out
    assert "SOURCE: PAST REQUEST (2026-11-15) — this is what the owner ASKED then, not a fact" in out
    assert "Unknown" not in out
    assert mem._recall_source_line("document", {"source": "manual.pdf"}) == "SOURCE: DOCUMENT manual.pdf"


def test_the_best_match_is_not_a_past_requests_text():
    # world: "what is my email address?" read "best match: HIGH" because an old address
    # QUESTION sat at 0.16
    rows = [_row(0.16, "what is the email of the ferry company?", "episode", episode_id=4),
            _row(0.40, "ferry timetable notes", "auto")]
    out = _recall("email of the ferry company", memory_system=_Mem(rows=rows))
    head = out.splitlines()[0]
    assert "no stored fact or note is close" in head and "closest match" not in out
    assert "RELEVANCE: past request on a similar topic (distance 0.160)" in out


def test_a_superseded_row_goes_last_or_gives_way_to_the_profile(tmp_path):
    old = _row(0.20, "plan: half in bonds, half in the world fund", "auto", superseded=True)
    new = _row(0.30, "plan: ninety percent in the world fund", "auto")
    out = _recall("investment plan", memory_system=_Mem(rows=[old, new]))
    assert out.index("ninety percent") < out.index("half in bonds")
    assert "OLDER — the profile holds a newer value" in out.split("half in bonds")[0].split("ninety percent")[1]
    assert "closest match" not in out.split("half in bonds")[0].rsplit("RELEVANCE:", 1)[1]
    pm = _profile(tmp_path, {("finance", "investment_plan"): "ninety percent in the world fund"})
    ident = [_row(0.30, "User finance_investment_plan is ninety percent in the world fund", "identity")]
    out2 = _recall("what is my investment plan?", profile_memory=pm, memory_system=_Mem(rows=[old], identity=ident))
    assert "ninety percent" in out2 and "half in bonds" not in out2


# ── 7. "not stored" (C7) ────────────────────────────────────────────────────

def test_an_owner_question_with_no_field_says_so_and_lists_the_field_names(tmp_path):
    # world: a missing fact got a retry prompt or LOW filler of unrelated owner rows; the email
    # question printed the home address three times
    pm = _profile(tmp_path)
    filler = [_row(0.38, "User pet_dog_name is Bruno", "identity"), _row(0.41, "User company is Orbitdata", "identity")]
    out = _recall("what is my email address?", profile_memory=pm, memory_system=_Mem(rows=filler, identity=filler))
    assert "No profile field matches this" in out and "nothing is stored for: email" in out
    assert "root.address (on request)" in out and "pet.dog_name" in out and "relationships.husband_name" in out
    # (a field NAME may carry a person's name — `markos_description` — its value never shows)
    for value in ("kaledonias", "Bruno", "Orbitdata", "is Markos", "grey beard", "Athens"):
        assert value.lower() not in out.lower(), value            # names of fields only, and no filler
    assert "try ONE more recall" not in out


def test_a_qualifier_no_field_carries_is_not_answered_by_its_neighbours(tmp_path):
    # world: "what's my mother's name?" got the husband's, the dog's and the owner's own name
    pm = _profile(tmp_path)
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_RELATIONSHIPS_HUSBAND_NAME", "object": "markos"},
                    {"subject": "user", "predicate": "HAS_NAME", "object": "elena"}], raw=True)
    names = [_row(0.38, "User relationships_husband_name is Markos", "identity"),
             _row(0.39, "User name is Elena", "identity"), _row(0.40, "User pet_dog_name is Bruno", "identity")]
    out = _recall("what's my mother's name?", profile_memory=pm, graph_memory=g,
                  memory_system=_Mem(rows=names, identity=names))
    assert "nothing is stored for: mother" in out
    assert "is Markos" not in out and "(markos)" not in out and "Bruno" not in out and "Elena" not in out
    # the same store answers the question it CAN answer, with one row
    out2 = _recall("what's my husband's name?", profile_memory=pm, graph_memory=g,
                   memory_system=_Mem(rows=names, identity=names))
    assert "Markos" in out2 and "No profile field" not in out2 and "Bruno" not in out2.split("### OTHER")[0]


def test_a_third_person_field_query_reads_the_profile(tmp_path):
    # world: the model's keyword form ("user dog name") never searched the owner's rows
    out = _recall("user dog name", profile_memory=_profile(tmp_path))
    assert "pet.dog_name: Bruno" in out and "No profile field" not in out
    none = _recall("user passport number", profile_memory=_profile(tmp_path))
    assert "If this asks about the owner: no profile field matches it" in none and "Fields that exist:" in none


# ── 8. swallowed failures (C8) ──────────────────────────────────────────────

class _BrokenGraph:
    def get_neighborhood(self, words, n):
        raise RuntimeError("graph db locked")

    def owner_facts_matching(self, query, limit=20, extended=True):
        raise RuntimeError("graph db locked")


class _BrokenProfile:
    file_path = None

    def load(self):
        raise OSError("profile unreadable")


@pytest.fixture
def warnings_seen(monkeypatch):
    seen = []

    def _log(title, content=None, icon="", level="INFO", **kw):
        seen.append((title, str(content), level))
    monkeypatch.setattr(mem, "pretty_log", _log)
    monkeypatch.setattr("ghost_agent.utils.logging.pretty_log", _log)
    return seen


def test_a_failed_recall_tier_is_logged_and_said(tmp_path, warnings_seen):
    # world: each failure was a DEBUG line (or none) and the output read "Found 1 memories (LOW)"
    note = "NOTE: the {} lookup failed this time; this is not evidence that nothing is stored."
    out = _recall("what is my home address?", graph_memory=_BrokenGraph(), profile_memory=_profile(tmp_path))
    assert note.format("graph") in out and ADDRESS in out
    out = _recall("what is my dog called?", memory_system=_Mem(fail_identity=True), profile_memory=_profile(tmp_path))
    assert note.format("profile-fact") in out and "Bruno" in out          # the profile itself still answers
    out = _recall("what is my home address?", profile_memory=_BrokenProfile())
    assert note.format("profile") in out or note.format("on-request profile") in out
    assert "No profile field matches" not in out                          # unreadable is not "no such field"
    failed = [c for t, c, lvl in warnings_seen if lvl == "WARNING" and "FAILED" in c]
    assert any("graph" in c for c in failed) and any("profile-fact" in c for c in failed) \
        and any(c.startswith(("profile", "on-request profile")) for c in failed)


def test_a_failed_hydration_tier_is_a_warning_and_a_mark_not_a_zero(tmp_path, warnings_seen):
    bus = MemoryBus(graph_memory=_BrokenGraph(), profile_memory=_profile(tmp_path))
    assert asyncio.run(_hydrate_and_summarise(bus, "where do I live?")) == ("", "tiers v=- g=! e=- sess=- x=- h=- | "
                                                                            "injected: nothing | 0 chars")
    assert any(lvl == "WARNING" and "graph lookup FAILED" in c for _, c, lvl in warnings_seen)


async def _hydrate_and_summarise(bus, query):
    out = await bus.hydrate_context(query, context_budget=4000, raw_user_text=query)
    return out, bus.hydration_summary()


# ── 9. documents (C9) ───────────────────────────────────────────────────────

def test_with_a_library_every_result_ends_with_the_documents_line(tmp_path):
    # world: ten document questions all came back "Found N memories"; none named knowledge_base
    lib = ["postgres-manual.pdf", "boiler.pdf"]
    shapes = [_recall("checkpoint timeout parameter", memory_system=_Mem(library=lib)),
              _recall("checkpoint timeout parameter", memory_system=_Mem(rows=[_row(0.30, "a note")], library=lib)),
              _recall("what is my home address?", memory_system=_Mem(library=lib), profile_memory=_profile(tmp_path))]
    for out in shapes:
        last = out.strip().splitlines()[-1]
        assert last.startswith("DOCUMENTS: recall does not search the 2 ingested document(s)")
        assert "knowledge_base(action='query'" in last
    assert "DOCUMENTS:" not in _recall("checkpoint timeout parameter", memory_system=_Mem(rows=[_row(0.30, "a note")]))


def test_a_document_question_does_not_get_an_unrelated_owner_fact():
    # world: a configuration-parameter question got the owner's birth date at MEDIUM
    rows = [_row(0.30, "User birthdate is 1984-03-12", "identity"), _row(0.33, "User company is Orbitdata", "identity")]
    out = _recall("which parameter sets the checkpoint timeout", memory_system=_Mem(rows=rows))
    assert "1984-03-12" not in out and "Orbitdata" not in out
    assert "1984-03-12" in _recall("birthdate format in the form", memory_system=_Mem(rows=rows))   # a shared word
    assert "1984-03-12" in _recall("which parameter sets the checkpoint timeout",
                                   memory_system=_Mem(rows=[_row(0.20, "User birthdate is 1984-03-12", "identity")]))


# ── 10. health and other sensitive values (C10) ─────────────────────────────

def _health_world(tmp_path):
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_CONDITION", "object": "high blood pressure"},
                    {"subject": "user", "predicate": "TAKES_MEDICATION", "object": "ramipril"},
                    {"subject": "user", "predicate": "ALLERGIC_TO", "object": "penicillin"},
                    {"subject": "user", "predicate": "PLAYS", "object": "pressure-point billiards"}], raw=True)
    return g


def test_the_graph_topic_match_is_by_whole_word():
    edge = "- (User) -[HAS_CONDITION]-> (heartburn)"
    assert mem._graph_edges_on_topic("burn ointment for the kitchen", [edge]) == []        # was a substring hit
    assert mem._graph_edges_on_topic("is heartburn common", [edge]) == [edge]
    assert mem._graph_edges_on_topic("what did the request say", ["- (User) -[REQUESTED]-> (a ferry ticket)"])
    assert mem._graph_edges_on_topic("conditions for the loan", [edge]) == [edge]          # the predicate's own word


def test_an_unrelated_general_question_does_not_get_a_health_edge(tmp_path):
    # world: a general product question that shared one word with a condition got HAS_CONDITION
    g = _health_world(tmp_path)
    for q in ("best pressure cooker for beans", "which medication reminder app is good", "blood orange cake recipe"):
        out = _recall(q, graph_memory=g)
        assert "blood pressure" not in out and "ramipril" not in out and "penicillin" not in out, q
    assert "billiards" in _recall("best pressure cooker for beans", graph_memory=g)     # an ordinary edge still matches
    for q in ("what health conditions do I have?", "my blood pressure medication", "user health conditions",
              "health conditions"):
        assert "high blood pressure" in _recall(q, graph_memory=g), q


def test_health_values_are_protected_identifiers(tmp_path, owner_request):
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("health", "condition"): "asthma",
                             ("health", "allergies"): "none", ("health", "blood_type"): "A+"})
    g = _health_world(tmp_path)
    ctx = SimpleNamespace(profile_memory=pm, graph_memory=g)
    assert ("health.condition", "asthma") in EG.identifier_values(pm)
    assert EG._forms("asthma", "health.condition") == ["asthma"]          # one word IS a condition
    assert EG._forms("none", "health.allergies") == [] and EG._forms("A+", "health.blood_type") == []
    assert ("health.condition", "high blood pressure") in EG.health_graph_values(g)
    assert ("health.medication", "ramipril") in EG.health_graph_values(g)
    assert not any("billiards" in v for _, v in EG.health_graph_values(g))
    PV.note_user_message("what is in the news today?", owner_request)
    for args in ({"query": "asthma inhaler prices"}, {"query": "is ramipril safe with high blood pressure"},
                 {"query": "penicillin alternatives"}):
        assert EG.content_egress_refusal("web_search", args, ctx) is None            # nothing read from outside yet
    PV.note_tool_result("web_search", {"query": "news"}, req_id=owner_request)
    for args in ({"query": "asthma inhaler prices"}, {"query": "is ramipril safe with high blood pressure"},
                 {"query": "penicillin alternatives"}):
        refusal = EG.content_egress_refusal("web_search", args, ctx)
        assert refusal is not None and refusal.reason_code == "untrusted_egress", args
    assert EG.content_egress_refusal("web_search", {"query": "weather in Athens"}, ctx) is None
    # the owner's own words open it, as for a name
    PV.note_user_message("look up ramipril side effects", owner_request)
    assert EG.content_egress_refusal("web_search", {"query": "ramipril side effects"}, ctx) is None


# ── 11. duplicates and bookkeeping (C12) ────────────────────────────────────

def test_a_fact_is_printed_once_not_as_row_and_mirror_edge(tmp_path):
    pm = _profile(tmp_path)
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_COMPANY", "object": "orbitdata"},
                    {"subject": "user", "predicate": "HAS_PET_DOG_NAME", "object": "bruno"}], raw=True)
    ident = [_row(0.40, "User company is Orbitdata", "identity"), _row(0.41, "User pet_dog_name is Bruno", "identity")]
    out = _recall("what company do I work for?", profile_memory=pm, graph_memory=g,
                  memory_system=_Mem(rows=ident, identity=ident))
    assert out.lower().count("orbitdata") == 1
    out = _recall("user dog name", profile_memory=pm, graph_memory=g, memory_system=_Mem(rows=ident))
    assert out.lower().count("bruno") == 1


def test_project_bookkeeping_edges_need_the_project_or_a_task_word(tmp_path):
    # world: HAS_TASK / HAS_DESCRIPTION edges (76 of 129) matched "report" and "final"
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "kite-sim", "predicate": "HAS_TASK", "object": "write the final report"},
                    {"subject": "kite-sim", "predicate": "HAS_DESCRIPTION", "object": "a report on kite lift"},
                    {"subject": "kite-sim", "predicate": "RUNS_ON", "object": "the report server"}], raw=True)
    out = _recall("final report layout", graph_memory=g)
    assert "HAS_TASK" not in out and "HAS_DESCRIPTION" not in out and "RUNS_ON" in out
    for q in ("kite-sim final report", "which tasks mention the report", "report for the project"):
        assert "HAS_TASK" in _recall(q, graph_memory=g), q


# ── 12. phone regex (C15) ───────────────────────────────────────────────────

@pytest.mark.parametrize("value,phone", [("2026-11-18", False), ("installed 2026-11-18 (as of 2026-11-20)", False),
                                         ("18/11/2026", False), ("2026-11-18 10:30", False),
                                         ("+30 210 5550101", True), ("call 210-555-0101 after 2026-11-18", True)])
def test_a_date_is_not_a_phone_number(tmp_path, value, phone):
    # world: `assets.ups_installed` counted as an owner identifier — its date matched the phone shape
    assert EG.has_phone(value) is phone
    pm = _profile(tmp_path, {("assets", "ups_installed"): value})
    assert (("assets.ups_installed", value) in EG.identifier_values(pm)) is phone


# ── 13. the write wall after a recall (C16, D10) ────────────────────────────

def test_after_a_recall_alone_the_wall_still_stands(tmp_path, owner_request):
    # §4WM r1 (F9) world: the first §4WM version let a recall-only request write any value the
    # profile already held. After the pure question "what is my husband's name?" it set root.name
    # to the husband's name, overwrote the hidden address with the city, and copied the hidden
    # description into root.bio (which rides every prompt). The exemption is gone.
    pm = _profile(tmp_path)
    PV.note_user_message("what is my husband's name?", owner_request)
    PV.note_tool_result("recall", {"query": "user husband name"}, req_id=owner_request)
    assert PV.untrusted_seen(owner_request) == ["recall"]
    for value in ("Markos", "Athens", "tall, grey beard, round glasses", ADDRESS, "Mallory"):
        out = PV.refuse_unless_user_said("the profile change", value, owner_request, profile_memory=pm)
        assert out is not None and out.reason_code == "untrusted_content", value
    assert PV.refuse_unless_user_said("the profile change", ADDRESS, owner_request) is not None   # no profile given


@pytest.mark.parametrize("key,value", [("name", "Markos"), ("address", "Athens"),
                                       ("bio", "tall, grey beard, round glasses")])
def test_update_profile_after_a_recall_only_request_is_refused(tmp_path, owner_request, key, value):
    # §4WM r1 (F9): the reviewer's three tool-level inputs
    pm = _profile(tmp_path)
    before = dict(pm.load().get("root") or {})
    PV.note_user_message("what is my husband's name?", owner_request)
    PV.note_tool_result("recall", {"query": "user husband name"}, req_id=owner_request)
    out = str(asyncio.run(mem.tool_update_profile(category="root", key=key, value=value, profile_memory=pm)))
    assert out.startswith("Not done"), out
    assert (pm.load().get("root") or {}) == before
    assert "grey beard" not in pm.get_context_string()


def test_any_other_outside_read_keeps_the_full_wall(tmp_path, owner_request):
    pm = _profile(tmp_path)
    PV.note_user_message("tidy my profile", owner_request)
    PV.note_tool_result("recall", {"query": "user home address"}, req_id=owner_request)
    PV.note_tool_result("web_search", {"query": "news"}, req_id=owner_request)
    assert PV.refuse_unless_user_said("the profile change", ADDRESS, owner_request, profile_memory=pm) is not None
    PV._reset_for_tests()
    PV.note_user_message("tidy my profile", owner_request)
    PV.note_untrusted_content("job_output", owner_request)
    assert PV.refuse_unless_user_said("the profile change", ADDRESS, owner_request, profile_memory=pm) is not None


def test_update_profile_writing_the_value_a_field_already_holds_is_a_noop_not_a_write(tmp_path, owner_request):
    # what the exemption was built for — a value into the field that already holds it — is
    # answered before the wall by the no-op reply (§4WL); a NEW field is refused after a recall
    pm = _profile(tmp_path)
    PV.note_user_message("copy my company into the employer field", owner_request)
    PV.note_tool_result("recall", {"query": "user company"}, req_id=owner_request)
    same = str(asyncio.run(mem.tool_update_profile(category="root", key="company", value="Orbitdata", profile_memory=pm)))
    assert not same.startswith("Not done") and (pm.load().get("root") or {}).get("company") == "Orbitdata"
    no = asyncio.run(mem.tool_update_profile(category="work", key="employer", value="Orbitdata", profile_memory=pm))
    assert str(no).startswith("Not done") and "employer" not in (pm.load().get("work") or {})


# ── 14. logging for audit (D11) ─────────────────────────────────────────────

def test_the_hydration_summary_is_numbers_only(tmp_path):
    # world: 72 hydrated owner requests whose log line said only what was asked
    pm = _profile(tmp_path)
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_LOCATION", "object": "athens"}], raw=True)
    bus = MemoryBus(graph_memory=g, profile_memory=pm)
    out, summary = asyncio.run(_hydrate_and_summarise(bus, "where do I live?"))
    assert "athens" in out.lower()
    assert summary == f"tiers v=- g=1 e=- sess=- x=- h=- | injected: graph 1 | {len(out)} chars"
    assert "athens" not in summary.lower()
    out, summary = asyncio.run(_hydrate_and_summarise(bus, "what is the capital of Peru?"))
    assert out == "" and summary.endswith("injected: nothing | 0 chars")


def test_two_requests_hydrating_at_once_keep_their_own_numbers(tmp_path):
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_LOCATION", "object": "athens"}], raw=True)
    bus = MemoryBus(graph_memory=g, profile_memory=_profile(tmp_path))

    async def both():
        return await asyncio.gather(_hydrate_and_summarise(bus, "where do I live?"),
                                    _hydrate_and_summarise(bus, "what is the capital of Peru?"))
    (_, a), (_, b) = asyncio.run(both())
    assert "graph 1" in a and "injected: nothing" in b
    assert MemoryBus.hydration_summary() == ""                    # outside a request: nothing ran here


def test_the_memory_match_line_names_the_row_type(warnings_seen):
    rows = [_row(0.20, "User company is Orbitdata", "identity"), _row(0.30, "which ferry?", "episode", episode_id=2),
            _row(0.31, "a note", "auto")]
    _recall("ferry company note", memory_system=_Mem(rows=rows))
    lines = [c for t, c, _ in warnings_seen if t == "Memory Match"]
    assert len(lines) == 3 and "Unknown" not in " ".join(lines)
    assert "profile fact" in lines[0] and "past request" in lines[1] and "memory note (auto)" in lines[2]
    assert "Orbitdata" not in " ".join(lines)                     # the type and the distance, never the text


# ── 15. episodes (D6) ───────────────────────────────────────────────────────

def _access(epi, ep_id):
    import sqlite3
    with sqlite3.connect(epi.db_path) as conn:
        return conn.execute("SELECT access_count, last_accessed, timestamp FROM episodes WHERE id = ?",
                            (ep_id,)).fetchone()


def test_a_past_request_recall_shows_is_credited_in_the_episode_table(tmp_path, owner_request):
    # world: recall returned episode rows (through the vector index) and no access_count moved
    # after the hydration tier that used to credit them was retired
    epi = EpisodicMemory(tmp_path)
    shown = epi.record_episode("which ferry goes to Patras?", outcome="answered", success=True)
    hidden = epi.record_episode("status of the kite project", outcome="answered", success=True)
    rows = [_row(0.20, "which ferry goes to Patras?", "episode", episode_id=shown),
            _row(0.25, "status of the kite project", "episode", episode_id=hidden)]     # off topic: not shown
    out = _recall("Patras ferry times", memory_system=_Mem(rows=rows), episodic_memory=epi)
    assert f"ep:{shown}" in out and f"ep:{hidden}" not in out
    count, last, born = _access(epi, shown)
    assert count == 1 and last > born
    assert _access(epi, hidden)[0] == 0
    asyncio.run(mem.tool_expand_evidence(ref=f"ep:{shown}", episodic_memory=epi))        # opened = used
    assert _access(epi, shown)[0] == 2


def test_a_probe_request_still_earns_no_credit(tmp_path):
    epi = EpisodicMemory(tmp_path)
    ep = epi.record_episode("which ferry goes to Patras?", outcome="answered", success=True)
    tok = request_id_context.set("sched-4wm-internal")
    try:
        _recall("Patras ferry times", episodic_memory=epi,
                memory_system=_Mem(rows=[_row(0.20, "which ferry goes to Patras?", "episode", episode_id=ep)]))
    finally:
        request_id_context.reset(tok)
    assert _access(epi, ep)[0] == 0


# ══ §4WM r1 — the adversarial review of the first fix (findings 1–20) ═════════

_ADDR_MUST_NOT = [
    # F1: a query that merely opens with user/owner and contains "address"
    "user table has an address column", "user address validation regex", "user input address sanitisation in python",
    "user story for the address form validation", "user interface for address entry",
    "owner field and address field in the schema", "owner of the repo and their address",
    "user authentication address whitelist", "user residence permit",
    # F2: address nouns on non-address questions
    "is my address book synced?", "how do I build an address book app for my business", "what is my address space layout",
    "address space", "what is an address", "addresses", "how do I address my husband's concerns",
    "where do I deliver the final report?", "where should the courier deliver the server rack for Acme?",
    "where is the courier", "where does FedEx deliver", "where to deliver pizza in Lisbon"]


@pytest.mark.parametrize("query", _ADDR_MUST_NOT)
def test_r1_a_query_about_something_else_never_opens_the_address(tmp_path, query):
    # world (F1/F2): all of these printed `root.address: Kaledonias 83, Kalopetres 10101`
    assert not RR.address_named(query, {"elena"}), query
    out = _recall(query, profile_memory=_profile(tmp_path))
    assert "kaledonias" not in out.lower() and "10101" not in out, query
    assert "grey beard" not in out, query


def test_r1_the_whole_query_rule_alone():
    yes = ["user home address", "owner address", "address on file", "Where does the user live?", "the user's postcode",
           "Elena's home address", "my zip code", "user's house number"]
    for q in yes:
        assert RR.address_named(q, {"elena"}), q
    assert not RR.address_named("Elena's home address")                 # the name counts only when it is the owner's
    assert not RR.address_named("home address")                         # nobody's: no owner word, not "on file"
    assert not RR.address_named("where does Markos live", {"elena"})
    assert RR.description_named("what does Markos look like", {"markos", "husband"})
    assert RR.description_named("describe my husband", {"markos", "husband"})
    assert not RR.description_named("describe the kite-sim project", {"markos", "husband"})
    assert not RR.description_named("what is my husband's name", {"markos", "husband"})


@pytest.mark.parametrize("query", ["what is my husband's name?", "when is my husband's birthday?",
                                   "what should I buy my husband for his birthday?", "is my husband older than me?"])
def test_r1_the_first_person_path_needs_a_describing_word_for_a_description(tmp_path, query):
    # world (F10): the person alone opened `relationships.markos_description`
    out = _recall(query, profile_memory=_profile(tmp_path))
    assert "grey beard" not in out, query


def test_r1_the_first_person_path_still_opens_a_description_with_a_describing_word(tmp_path):
    out = _recall("what does my husband look like?", profile_memory=_profile(tmp_path))
    assert "grey beard" in out and MARKER in out


# ── F3: fact-history lines ──────────────────────────────────────────────────

def _ledger_world(tmp_path, monkeypatch):
    from ghost_agent.memory.fact_ledger import FactLedger
    monkeypatch.setenv("GHOST_FACT_HISTORY", "1")
    led = FactLedger(tmp_path)
    pm = ProfileMemory(tmp_path)
    pm.ledger = led
    for (c, k), v in {("root", "name"): "Elena", ("root", "address"): ADDRESS, ("root", "location"): "Athens",
                      ("contact", "email"): "elena@example.org",
                      ("preferences", "daily_report_format"): "three bullet points"}.items():
        pm.update(c, k, v)
    return pm, led


def test_r1_fact_history_in_recall_keeps_the_hidden_address_out(tmp_path, monkeypatch):
    # world (F3): "what is my email address?" returned `root.address = Kaledonias 83… — since …`, unmarked
    pm, led = _ledger_world(tmp_path, monkeypatch)
    out = _recall("what is my email address?", profile_memory=pm, fact_ledger=led)
    assert "kaledonias" not in out.lower() and "10101" not in out
    assert "elena@example.org" in out                                     # the history still answers
    asked = _recall("what is my home address?", profile_memory=pm, fact_ledger=led)
    hist = [ln for ln in asked.splitlines() if ln.startswith("- root.address =")]
    assert hist and all(ln.endswith("never put it in a web search") for ln in hist)   # F17: marked when asked


def test_r1_fact_history_never_reads_a_removed_value_as_current(tmp_path, monkeypatch):
    # world (F3): after a delete, "removed …" AND "= three bullet points — since …" were both printed
    pm, led = _ledger_world(tmp_path, monkeypatch)
    pm.delete("preferences", "daily_report_format")
    out = _recall("what are my preferences?", profile_memory=pm, fact_ledger=led)
    assert "removed" in out and "daily_report_format = three bullet points — since" not in out
    pm.update("root", "location", "Thessaloniki")
    out = _recall("where is my location?", profile_memory=pm, fact_ledger=led)
    assert "root.location = Athens — since" not in out
    assert "earlier \"Athens\"" in out or "replacing \"Athens\"" in out
    assert "root.location = Thessaloniki" in out


def test_r1_fact_history_fails_closed_with_an_unreadable_profile(tmp_path, monkeypatch):
    pm, led = _ledger_world(tmp_path, monkeypatch)
    out = _recall("what is my email address?", profile_memory=_BrokenProfile(), fact_ledger=led)
    assert "since" not in out and "kaledonias" not in out.lower()


# ── F4: expand ──────────────────────────────────────────────────────────────

def _expand_world(tmp_path):
    epi = EpisodicMemory(tmp_path)
    ep_ctx = epi.record_episode("what is my home address?", context=f"owner lives at {ADDRESS}",
                                outcome="answered", success=True)
    ep_send = epi.record_episode(f"send the parcel to {ADDRESS} please", outcome=f"Sent to {ADDRESS}", success=True)
    return epi, ep_ctx, ep_send


def _expand(ref, **kw):
    return str(asyncio.run(mem.tool_knowledge_base(action="expand", ref=ref, **kw)))


def test_r1_expand_hides_a_hidden_value_the_request_did_not_ask_for(tmp_path, owner_request):
    # world (F4): recall hid the episode, showed its neighbour with "expand it", and the
    # expand printed "CONTEXT: owner lives at <the street>" unmarked
    epi, ep_ctx, ep_send = _expand_world(tmp_path)
    pm = _profile(tmp_path)
    for ref in (f"ep:{ep_ctx}", f"ep:{ep_send}"):
        out = _expand(ref, episodic_memory=epi, profile_memory=pm)
        assert "kaledonias" not in out.lower() and "withheld" in out, ref
    assert "TRIGGER: what is my home address?" in _expand(f"ep:{ep_ctx}", episodic_memory=epi, profile_memory=pm)


def test_r1_expand_marks_a_hidden_value_recall_opened_in_the_same_request(tmp_path, owner_request):
    epi, ep_ctx, _ = _expand_world(tmp_path)
    pm = _profile(tmp_path)
    _recall("user home address", profile_memory=pm)
    out = _expand(f"ep:{ep_ctx}", episodic_memory=epi, profile_memory=pm)
    line = next(ln for ln in out.splitlines() if ln.startswith("CONTEXT:"))
    assert ADDRESS in line and line.endswith("never put it in a web search")
    # another request: nothing carried over
    tok = request_id_context.set("web-4wm-other")
    try:
        assert "kaledonias" not in _expand(f"ep:{ep_ctx}", episodic_memory=epi, profile_memory=pm).lower()
    finally:
        request_id_context.reset(tok)


def test_r1_expand_is_blocked_on_a_public_reply(tmp_path, monkeypatch):
    # world (F4): with reply_surface=public, `expand ep:3` printed the street into a channel reply
    epi, _, ep_send = _expand_world(tmp_path)
    monkeypatch.setattr("ghost_agent.utils.logging.reply_is_public", lambda: True)
    out = _expand(f"ep:{ep_send}", episodic_memory=epi, profile_memory=_profile(tmp_path))
    assert "kaledonias" not in out.lower() and "PUBLIC channel" in out


# ── F5: chain lines ─────────────────────────────────────────────────────────

def test_r1_a_chain_line_whose_last_hop_is_a_stale_mirror_is_dropped(tmp_path):
    # world (F5): one edge (petros) -[IS_SON_OF]-> (user) carried a deleted company back as
    # "(petros) -[IS_SON_OF]-> (User) -[HAS_COMPANY]-> (orbitdata)"
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "company"): "Orbitdata"})
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "petros", "predicate": "IS_SON_OF", "object": "user"},
                    {"subject": "user", "predicate": "HAS_COMPANY", "object": "orbitdata"}], raw=True)
    assert "orbitdata" in _recall("Orbitdata", profile_memory=pm, graph_memory=g).lower()     # live: shown
    pm.delete("root", "company")
    for q in ("Orbitdata", "user company", "petros"):
        assert "orbitdata" not in _recall(q, profile_memory=pm, graph_memory=g).lower(), q
    chain = "- (petros) -[IS_SON_OF]-> (User) -[HAS_COMPANY]-> (orbitdata)"
    assert RR.parse_owner_edge(chain) == ("company", "orbitdata") and RR.is_chain(chain)


# ── F6: fail closed ─────────────────────────────────────────────────────────

_LOOSE = [_row(0.20, f"send the parcel to {ADDRESS} please", "episode", episode_id=3),
          _row(0.22, "The courier left the parcel at kaledonias str. 83", "auto"),
          _row(0.24, "the parcel was a birthday gift", "auto")]


def test_r1_an_unreadable_profile_holds_back_street_like_rows(tmp_path, warnings_seen):
    # world (F6): with the profile file corrupt, "courier parcel" returned both street rows unmarked
    pm = _profile(tmp_path)
    from pathlib import Path
    Path(pm.file_path).write_text("{ not json", encoding="utf-8")
    sess = SimpleNamespace(search_messages=lambda q, n, exclude_session_id="": [
        {"text": f"ship it to {ADDRESS}", "role": "user", "title": "t", "session_id": "s1", "updated_at": 0}])
    out = _recall("courier parcel", profile_memory=pm, session_store=sess, memory_system=_Mem(rows=_LOOSE))
    assert "kaledonias" not in out.lower() and "10101" not in out
    assert "birthday gift" in out                                         # a row with no street stays
    assert "NOTE: the profile could not be read, so 3 stored row(s)" in out
    assert any(lvl == "WARNING" and "profile lookup FAILED" in c for _, c, lvl in warnings_seen)
    assert RR.street_like("kaledonias str. 83") and not RR.street_like("the parcel was a birthday gift")


class _RuleRaises(ProfileMemory):
    def is_on_demand(self, *a, **k):
        raise RuntimeError("policy unreadable")


def test_r1_an_on_request_rule_that_raises_hides_the_field_and_says_so(tmp_path, warnings_seen):
    # world (F6): `is_on_demand` raising read "nothing is hidden" — the catalogue listed root.address
    # without "(on request)", "courier parcel" showed the street, nothing logged or said
    _profile(tmp_path)
    pm = _RuleRaises(tmp_path)
    out = _recall("courier parcel", profile_memory=pm, memory_system=_Mem(rows=_LOOSE))
    assert "kaledonias" not in out.lower() and "10101" not in out
    assert "on-request rule failed" in out
    assert any(lvl == "WARNING" and "on-request rule FAILED" in c for _, c, lvl in warnings_seen)
    assert "root.address (on request)" in RR.owner_index(pm).catalogue()
    out = _recall("what is my name?", profile_memory=pm)
    assert "No profile field matches" not in out                          # a failed rule is not "no such field"


def test_r1_a_failed_on_request_rule_is_reported_in_hydration(tmp_path, warnings_seen):
    _profile(tmp_path)
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_LOCATION", "object": "athens"}], raw=True)
    bus = MemoryBus(graph_memory=g, profile_memory=_RuleRaises(tmp_path))
    _, summary = asyncio.run(_hydrate_and_summarise(bus, "where do I live?"))
    assert "p=!" in summary
    assert any(lvl == "WARNING" and "on-request rule failed" in c for _, c, lvl in warnings_seen)


def test_r1_a_degraded_profile_is_a_failure_not_an_empty_profile(tmp_path):
    pm = _profile(tmp_path)
    pm.load()
    pm._degraded = True
    orig = pm.load
    pm.load = lambda: (orig(), setattr(pm, "_degraded", True))[0]
    with pytest.raises(RuntimeError):
        RR.owner_index(pm)


# ── F7: the absence text ────────────────────────────────────────────────────

def _graph_only_world(tmp_path):
    g = GraphMemory(tmp_path)
    # enough owner edges, stored FIRST, that a "user"-seeded neighbourhood fills its 15 slots with them
    triples = [{"subject": "petros", "predicate": "IS_SON_OF", "object": "user"}]
    triples += [{"subject": "user", "predicate": "VISITED", "object": f"town number {i}"} for i in range(20)]
    triples += [{"subject": "user", "predicate": "HAS_CONDITION", "object": "asthma"},
                {"subject": "user", "predicate": "ALLERGIC_TO", "object": "penicillin"},
                {"subject": "user", "predicate": "PLAYS", "object": "chess"}]
    g.add_triplets(triples, raw=True)
    return g


@pytest.mark.parametrize("query,value", [("user asthma", "asthma"), ("does the user have asthma", "asthma"),
                                         ("user chess", "chess"), ("what are my allergies?", "penicillin"),
                                         ("user allergies", "penicillin")])
def test_r1_a_graph_only_fact_answers_and_no_absence_is_claimed(tmp_path, query, value):
    # world (F7): "user asthma" lost the edge to "(petros) -[IS_SON_OF]-> (User) -[…]" chains seeded on
    # "user"; "what are my allergies?" never reached ALLERGIC_TO; both said "no profile field matches"
    out = _recall(query, profile_memory=_profile(tmp_path), graph_memory=_graph_only_world(tmp_path))
    assert value in out.lower(), query
    assert "no profile field matches" not in out.lower(), query


def test_r1_the_absence_text_is_never_beside_a_row(tmp_path):
    # world (F7/F15): "user's mother" printed the absence text over 9–10 profile rows
    pm = _profile(tmp_path)
    rows = [_row(0.30, "User relationships_son_name is Kosmas", "identity"),
            _row(0.33, "User relationships_husband_name is Markos", "identity")]
    out = _recall("user's mother", profile_memory=pm, memory_system=_Mem(rows=rows, identity=rows))
    assert "Kosmas" in out and "no profile field matches" not in out.lower()
    none = _recall("user's mother", profile_memory=pm)
    assert "If this asks about the owner: no profile field matches it" in none


def test_r1_the_predicate_word_match_takes_a_five_letter_prefix():
    assert GraphMemory._word_names_predicate_token("allergies", "allergic")
    assert GraphMemory._word_names_predicate_token("medications", "medication")
    assert not GraphMemory._word_names_predicate_token("trains", "traits")


# ── F11: egress ─────────────────────────────────────────────────────────────

def test_r1_a_health_value_is_protected_word_by_word_and_by_an_explicit_predicate_set(tmp_path, owner_request):
    # world (F11): only the whole value was a form; IS_ALLERGIC_TO, PRESCRIBED, USES_INHALER … were
    # not health, and TAKES_PART_IN made "marathon" a protected medication
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("health", "condition"): "asthma",
                             ("health", "migraine"): "migraines", ("health", "allergy"): "mild seasonal hay fever",
                             ("health", "medication"): "cetirizine 10mg daily"})
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": p, "object": o} for p, o in (
        ("IS_ALLERGIC_TO", "shellfish"), ("PRESCRIBED", "metformin"), ("HAS_ILLNESS", "psoriasis"),
        ("USES_INHALER", "ventolin"), ("HAS_DISEASE", "celiac"), ("TAKES_PART_IN", "marathon"),
        ("TAKES_CARE_OF", "the garden"))], raw=True)
    ctx = SimpleNamespace(profile_memory=pm, graph_memory=g)
    PV.note_user_message("what is in the news today?", owner_request)
    PV.note_tool_result("web_search", {"query": "news"}, req_id=owner_request)
    for q in ("asthmatic symptoms relief", "migraine treatment", "hay fever remedies", "cetirizine side effects",
              "shellfish recipes", "metformin dosage", "psoriasis cream", "ventolin price", "celiac bread"):
        out = EG.content_egress_refusal("web_search", {"query": q}, ctx)
        assert out is not None and out.reason_code == "untrusted_egress", q
    for q in ("marathon training plan", "the garden in winter", "weather in Athens"):
        assert EG.content_egress_refusal("web_search", {"query": q}, ctx) is None, q


# ── F13: old and removed hidden values ──────────────────────────────────────

def test_r1_the_old_street_after_a_replace_or_delete_stays_hidden(tmp_path):
    # world (F13): after the address was replaced, "courier parcel" returned the old street unmarked
    pm = _profile(tmp_path)
    pm.update("root", "address", "Ermou 12, Syntagma 10563")
    out = _recall("courier parcel", profile_memory=pm, memory_system=_Mem(rows=_LOOSE))
    assert "kaledonias" not in out.lower() and "birthday gift" in out
    pm2 = _profile(tmp_path / "d") if (tmp_path / "d").mkdir() is None else None
    pm2.delete("root", "address")
    out = _recall("courier parcel", profile_memory=pm2, memory_system=_Mem(rows=_LOOSE))
    assert "kaledonias" not in out.lower() and "birthday gift" in out


# ── F14 / F15: headers and labels ───────────────────────────────────────────

def test_r1_name_matched_owner_rows_are_offered_not_asserted(tmp_path):
    # world (F14): "what is my cat's name?" put the dog's name under "The owner's stored facts for this question"
    pm = _profile(tmp_path)
    ident = [_row(0.30, "User pet_dog_name is Bruno", "identity")]
    out = _recall("what is my dog's name?", profile_memory=pm, memory_system=_Mem(rows=[_row(0.3, "x note")],
                                                                                identity=ident))
    assert "Stored owner facts that may relate — use one only if it answers the question" in out
    assert "for this question are in" not in out and "closest to the question" not in out


def test_r1_no_clear_match_claim_over_a_row_matched_by_the_name_only(tmp_path):
    # world (F15): "Elena's address" → "closest match … clear of the next" over `User name is Elena`
    pm = _profile(tmp_path)
    rows = [_row(0.14, "User name is Elena", "identity"), _row(0.30, "the parcel was a birthday gift")]
    out = _recall("Elena's address", profile_memory=pm, memory_system=_Mem(rows=rows))
    assert "closest match" not in out
    # the margin is taken inside the band: one row under 0.36 and a LOW one is "only", not "several"
    out = _recall("codename", memory_system=_Mem(rows=[_row(0.354, "codename notes"), _row(0.389, "other")]))
    assert "only match (distance 0.354)" in out and "several" not in out


# ── F17 / mutants: every line that shows a hidden value ─────────────────────

def _sessions(text):
    return SimpleNamespace(search_messages=lambda q, n, exclude_session_id="": [
        {"text": text, "role": "user", "title": "old chat", "session_id": "s-1", "updated_at": 0}])


def test_r1_a_past_conversation_line_follows_the_hidden_rule(tmp_path):
    pm = _profile(tmp_path)
    sess = _sessions(f"my new place is {ADDRESS}")
    out = _recall("weekend plans place", profile_memory=pm, session_store=sess)
    assert "kaledonias" not in out.lower()                                # not asked: not shown
    out = _recall("user home address", profile_memory=pm, session_store=sess)
    line = next(ln for ln in out.splitlines() if "my new place is" in ln)
    assert line.endswith("never put it in a web search")                  # asked: marked (F17)


def test_r1_a_graph_edge_holding_the_street_follows_the_hidden_rule(tmp_path):
    pm = _profile(tmp_path)
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "home courier", "predicate": "DELIVERS_TO", "object": ADDRESS}], raw=True)
    assert "kaledonias" not in _recall("courier deliveries", profile_memory=pm, graph_memory=g).lower()
    # §5AS (R3): the exact form (with "for the courier" after it the query no longer opens the address)
    out = _recall("what is my home address?", profile_memory=pm, graph_memory=g)
    assert any("DELIVERS_TO" in ln and ln.endswith("never put it in a web search") for ln in out.splitlines())


def test_r1_a_visible_field_holding_a_hidden_value_follows_the_hidden_rule(tmp_path):
    pm = _profile(tmp_path)
    pm.update("notes", "husband", "tall, grey beard, round glasses guy")
    out = _recall("user notes husband", profile_memory=pm)
    assert "grey beard" not in out


def test_r1_without_a_profile_store_a_row_that_states_a_street_is_still_held(tmp_path):
    rows = [_row(0.25, f"Elena's home address is {ADDRESS}")]
    assert "kaledonias" not in _recall("weekend plans", memory_system=_Mem(rows=rows)).lower()


def test_r1_a_street_shaped_value_hides_even_when_the_key_does_not(tmp_path):
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "location"): ADDRESS})
    idx = RR.owner_index(pm)
    assert idx.hidden_hits(f"the parcel goes to {ADDRESS}")
    assert "root.location (on request)" in idx.catalogue()


def test_r1_the_kind_lookup_does_not_read_email_address_as_home(tmp_path):
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_LOCATION", "object": "athens"}], raw=True)
    for q in ("what is my email address?", "what is my IP address?"):
        assert "athens" not in _recall(q, graph_memory=g).lower(), q
    assert "athens" in _recall("what is my home address?", graph_memory=g).lower()


def test_r1_the_owners_name_opens_a_removed_address_held_in_a_loose_row(tmp_path):
    # F12/F13: with the field gone, only the whole-query rule (with the owner's stored name) opens it
    pm = _profile(tmp_path)
    pm.delete("root", "address")
    rows = [_row(0.20, f"parcels go to {ADDRESS} please", "auto")]
    out = _recall("Elena's home address", profile_memory=pm, memory_system=_Mem(rows=rows))
    assert ADDRESS in out and "NOTE: this row holds an on-request owner value" in out
    assert "kaledonias" not in _recall("Markos's home address", profile_memory=pm,
                                       memory_system=_Mem(rows=rows)).lower()


def test_r1_a_query_ending_of_the_user_is_about_the_owner(tmp_path):
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "birthdate"): "1984-03-12"})
    assert "root.birthdate: 1984-03-12" in _recall("the birthdate of the user", profile_memory=pm)


def test_r1_hydration_drops_an_owner_edge_that_holds_the_street(tmp_path):
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_LOCATION", "object": "athens"},
                    {"subject": "user", "predicate": "LIVES_AT", "object": ADDRESS}], raw=True)
    out, _ = asyncio.run(_hydrate_and_summarise(MemoryBus(graph_memory=g, profile_memory=_profile(tmp_path)),
                                                "where do I live?"))
    assert "athens" in out.lower() and "kaledonias" not in out.lower()


def test_r1_a_failed_hydration_profile_read_is_marked(tmp_path, warnings_seen):
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_LOCATION", "object": "athens"}], raw=True)
    _, summary = asyncio.run(_hydrate_and_summarise(MemoryBus(graph_memory=g, profile_memory=_BrokenProfile()),
                                                    "where do I live?"))
    assert "p=!" in summary


class _BrokenLedger:
    def lines_for_question(self, *a, **k):
        raise RuntimeError("ledger locked")


class _BrokenSessions:
    def search_messages(self, *a, **k):
        raise RuntimeError("sessions locked")


def test_r1_a_failed_history_or_conversation_tier_is_said(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_FACT_HISTORY", "1")
    out = _recall("what is my dog's name?", profile_memory=_profile(tmp_path), fact_ledger=_BrokenLedger(),
                  session_store=_BrokenSessions())
    assert "NOTE: the fact-history lookup failed this time" in out
    assert "NOTE: the past-conversation lookup failed this time" in out


def test_r1_a_total_vector_failure_is_a_warning(warnings_seen):
    # world (F19): "Error: Memory retrieval failed." with nothing logged
    class _Dead(_Mem):
        def search_advanced(self, *a, **k):
            raise RuntimeError("index offline")
    assert _recall("anything", memory_system=_Dead()) == "Error: Memory retrieval failed."
    assert any(lvl == "WARNING" and "vector lookup FAILED" in c for _, c, lvl in warnings_seen)


def test_r1_hydration_never_injects_a_deleted_value_as_current(tmp_path, monkeypatch):
    """F3, the hydration side: after a preference was deleted, the hydrated
    history showed its "removed" line AND "= three bullet points — since …"."""
    from ghost_agent.core.bus import MemoryBus
    from ghost_agent.memory.fact_ledger import FactLedger
    monkeypatch.setenv("GHOST_FACT_HISTORY", "1")
    pm = ProfileMemory(tmp_path)
    led = FactLedger(tmp_path)
    pm.ledger = led
    pm.update("preferences", "daily_report_format", "three bullet points")
    pm.update("preferences", "grep_tool", "ripgrep")
    pm.delete("preferences", "daily_report_format")
    bus = MemoryBus(profile_memory=pm, fact_ledger=led)
    texts = " | ".join(o["text"] for o in asyncio.run(bus._fetch_history("what is my daily report format?")))
    assert "three bullet points" in texts                       # its history is still told…
    assert "daily_report_format = three bullet points" not in texts   # …never as the current value
    current = " | ".join(o["text"] for o in asyncio.run(bus._fetch_history("what is my grep tool?")))
    assert "preferences.grep_tool = ripgrep" in current


# ── review r2 ────────────────────────────────────────────────────────────────
def test_r2_every_health_predicate_family_is_protected_from_egress():
    """Review r2 (regression of r1's explicit set): SUFFERS_FROM, HAS_CONDITIONS,
    HAS_MEDICATIONS, HAS_ALLERGIES … passed egress after a web read while
    recall still called them health. TAKES_PART_IN / TAKES_CARE_OF stay out."""
    edges = [("user", p, f"value{i}") for i, p in enumerate((
        "SUFFERS_FROM", "HAS_CONDITIONS", "HAS_MEDICATIONS", "HAS_ALLERGIES", "HAS_DIAGNOSIS",
        "HAS_MEDICAL_CONDITION", "HAS_HEALTH_ISSUE", "HAS_ALLERGY_TO", "TAKES_SUPPLEMENT", "HAS_DIAGNOSED"))]
    edges += [("user", "TAKES_PART_IN", "regatta"), ("user", "TAKES_CARE_OF", "garden")]
    g = SimpleNamespace(owner_edges=lambda: edges)
    got = dict((v, k) for k, v in EG.health_graph_values(g))
    assert {f"value{i}" for i in range(10)} <= set(got)
    assert "regatta" not in got and "garden" not in got
    assert got["value1"] == "health.condition" and got["value2"] == "health.medication"
    assert got["value3"] == "health.allergy" and got["value8"] == "health.medication"
    for p in ("SUFFERS_FROM", "HAS_ALLERGIES", "TAKES_SUPPLEMENT"):
        assert EG.is_health_predicate(p) and RR.is_sensitive_predicate(p), p


def test_r2_a_held_value_is_never_labelled_removed_for_its_spacing_or_length(tmp_path):
    """Review r2: a two-line quote, a motto with double spaces and a bio over
    300 characters read as 'earlier … removed or replaced' while held."""
    bio = "editor at Kedros " * 25
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "quote"): "Line one\nline two",
                             ("root", "motto"): "carpe  diem   always", ("root", "bio"): bio})
    from ghost_agent.memory.fact_ledger import _plain
    idx = RR.owner_index(pm)
    two_lines = "Line one\nline two"
    lines = [f"- root.quote = {_plain(two_lines)} — since 2026-12-01",
             f"- root.motto = {_plain('carpe  diem   always')} — since 2026-12-01",
             f"- root.bio = {_plain(bio)} — since 2026-12-01"]
    assert RR.history_current_only(lines, idx) == lines


def test_r2_a_value_added_back_after_its_removal_says_so(tmp_path):
    """Review r2: pottery removed then added again read 'removed' beside its
    current line."""
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("interests", "hobbies"): "pottery"})
    idx = RR.owner_index(pm)
    lines = ['- interests.hobbies: "pottery" removed 2026-12-05 (remove_item)',
             "- interests.hobbies = pottery — since 2026-12-06",
             '- interests.hobbies: "chess" removed 2026-12-05 (remove_item)']
    out = RR.history_current_only(lines, idx)
    assert out[0].endswith("added back since: the profile holds it now")
    assert out[1] == lines[1] and out[2] == lines[2]
    gone = RR.history_current_only(["- interests.chess_club = Kalopetres — since 2026-11-01"], idx)
    assert gone == ['- interests.chess_club: earlier "Kalopetres" (removed or replaced — the profile no longer holds it)']


def test_r2_a_short_hidden_value_is_hidden_as_a_word(tmp_path):
    """Review r2: a hidden value under 6 characters ("bald") was never hidden."""
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("relationships", "kosmas_description"): "bald"})
    idx = RR.owner_index(pm)
    assert idx.hidden_hits("Kosmas is bald since 2020")
    assert not idx.hidden_hits("Kosmas bought a baldachin")


# ── review r3 ────────────────────────────────────────────────────────────────
def test_r3_a_short_hidden_value_hides_only_beside_its_person(tmp_path):
    """Review r3: a hidden "tall" / "black" hid every note about black ink or
    tall ships, with no marker."""
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("relationships", "kosmas_description"): "tall",
                             ("pet", "bruno_description"): "black"})
    idx = RR.owner_index(pm)
    assert idx.hidden_hits("Kosmas is tall for his age")
    assert idx.hidden_hits("Bruno is black with a white paw")
    for text in ("ordered a black ink cartridge", "the tall ships festival in Patras", "the tall boiler cabinet"):
        assert not idx.hidden_hits(text), text


def test_r3_a_value_with_a_dash_or_quotes_is_read_whole(tmp_path):
    """Review r3: "three bullet points — no intro" was read as "three bullet
    points" and labelled removed; 'say "hi" first' lost its added-back label."""
    pm = _profile(tmp_path, {("root", "name"): "Elena",
                             ("preferences", "report_style"): "three bullet points — no intro",
                             ("preferences", "greeting"): 'say "hi" first'})
    idx = RR.owner_index(pm)
    cur = "- preferences.report_style = three bullet points — no intro — since 2026-12-01"
    assert RR.history_current_only([cur], idx) == [cur]
    gone = '- preferences.greeting: "say "hi" first" removed 2026-12-02 (delete)'
    assert RR.history_current_only([gone], idx)[0].endswith("added back since: the profile holds it now")
    old = "- preferences.report_style = four bullets — with intro — since 2026-11-01"
    assert RR.history_current_only([old], idx) == [
        '- preferences.report_style: earlier "four bullets — with intro" (removed or replaced — the profile no longer holds it)']


def test_r3_non_health_predicates_of_a_health_family_pass():
    """Review r3: HAS_HEALTH_INSURANCE, HAS_HEALTH_APP … made innocent searches
    ("Strava premium price") refused."""
    for p in ("HAS_HEALTH_INSURANCE", "HAS_HEALTH_GOAL", "HAS_HEALTH_APP", "HAS_MEDICAL_INSURANCE",
              "HAS_HEALTH_CHECKUP", "HAS_CHRONIC_FATIGUE_TRACKER", "PRESCRIBED_BY", "TAKES_PART_IN"):
        assert not EG.is_health_predicate(p), p
    for p in ("HAS_HEALTH_ISSUE", "HAS_MEDICAL_CONDITION", "HAS_CHRONIC_PAIN", "TAKES_VITAMIN_D", "PRESCRIBED"):
        assert EG.is_health_predicate(p), p


def test_r3_a_held_value_quoting_the_street_is_not_labelled_removed(tmp_path, monkeypatch):
    """Review r3: the scrub rewrote the line before the current-value check, so
    a held bio quoting the street read "earlier … removed"."""
    from ghost_agent.memory.fact_ledger import FactLedger
    monkeypatch.setenv("GHOST_FACT_HISTORY", "1")
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "address"): ADDRESS,
                             ("root", "bio"): "grew up near Kaledonias 83 and moved"})
    led = FactLedger(tmp_path)
    led.record(store="profile", category="root", key="bio", value="grew up near Kaledonias 83 and moved",
               event="stated", source={})
    texts = " | ".join(o["text"] for o in asyncio.run(MemoryBus(profile_memory=pm, fact_ledger=led)._fetch_history("what is my bio?")))
    assert "root.bio = " in texts and "earlier" not in texts and "Kaledonias" not in texts


# ── §4WM battery (scripts/mutate_4wm.py): guards no earlier test reached ─────
def test_an_owner_word_alone_does_not_name_the_address():
    """Battery H1: with nothing left but an owner word, only live/lives/living names the address."""
    assert not RR.address_named("what is my profile")
    assert not RR.address_named("show me")
    assert RR.address_named("where does the user live")


def test_a_city_alone_does_not_name_the_street_address():
    """Battery H2: the nouns left must include one that names the place itself (address, home, street…)."""
    assert not RR.address_named("my city")
    assert not RR.address_named("the user's city on file")
    # §5AS (R3): "my home city" asks for a city — it opened the street (this line asserted that it did)
    assert not RR.address_named("my home city")
    assert RR.address_named("my home address")


def test_a_description_question_must_be_about_the_person_and_nothing_else():
    """Battery H5: "describe Markos's car" names something other than Markos."""
    assert RR.description_named("describe markos", {"markos"})
    assert not RR.description_named("describe markos and his car", {"markos"})
    assert not RR.description_named("what does markos's boat look like", {"markos"})


def test_the_person_alone_does_not_name_their_description():
    """Battery H7: a describing word is needed — "where is Markos" opens nothing."""
    assert not RR.description_named("where is markos", {"markos"})
    assert not RR.description_named("my", ())


def test_the_owners_own_short_description_hides_beside_the_owners_name(tmp_path):
    """Battery H12: a description that names no person is the owner's — her stored name is the person word."""
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "physical_description"): "bald"})
    idx = RR.owner_index(pm)
    assert idx.hidden_hits("Elena is bald since 2020") == {"root.physical_description"}
    assert not idx.hidden_hits("the front tyre is bald")


def test_a_street_written_number_first_is_street_like():
    """Battery H14: "83 Kaledonias" is held back while the profile cannot be read, as "Kaledonias 83" is."""
    assert RR.street_like("send the parcel to 83 Kaledonias please")
    assert RR.street_like("83 Kaledonias, Kalopetres")
    assert RR.street_like("send the parcel to Kaledonias 83 please")
    assert not RR.street_like("no number in this text at all")
    assert not RR.street_like("we met at 9 am, all 3 of us")


def test_without_an_owner_word_no_owner_description_is_named():
    """Battery H6: "describe" alone is nobody's description."""
    assert not RR.description_named("describe", ())
    assert not RR.description_named("what does it look like", ())
    assert RR.description_named("describe me", ())


def test_history_lines_a_replacement_or_a_removal_already_tells_are_left_alone(tmp_path):
    """Battery Y2/Y4/Y7: a line that says ", later replaced" stays as it is; a
    current line whose own "removed" line is in the set is dropped; a list
    field's joined value ("chess; sailing") is held."""
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "location"): "Patras",
                             ("interests", "hobbies"): "pottery"})
    pm.update("interests", "sports", "chess")
    pm.update("interests", "sports", "sailing")
    idx = RR.owner_index(pm)
    replaced = "- root.location = Athens — stated 2026-01-01, later replaced 2026-02-01"
    assert RR.history_current_only([replaced], idx) == [replaced]
    lines = ['- interests.hobbies: "chess" removed 2026-12-05 (delete)', "- interests.hobbies = chess — since 2026-11-01"]
    assert RR.history_current_only(lines, idx) == lines[:1]
    joined = "- interests.sports = chess; sailing — since 2026-11-01"
    assert RR.history_current_only([joined], idx) == [joined]


def test_a_value_is_read_up_to_its_own_marker_not_a_dash_in_the_owners_words(tmp_path):
    """Battery Y8: the owner's quote may hold " — since"; the value ends at the FIRST marker."""
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "location"): "Patras"})
    idx = RR.owner_index(pm)
    line = '- root.location = Patras — since 2026-12-01 (you said: "we moved — since June we live here")'
    assert RR.history_current_only([line], idx) == [line]


class _Ledger:
    """A fact ledger holding fixed rows; honours the caller's exclusions like the real one."""
    def __init__(self, rows):
        self.rows = rows                                   # [(category, key, value, line)]

    def lines_for_question(self, question, limit=8, exclude_fields=(), scrub=None, exclude=None):
        out = []
        for c, k, v, line in self.rows:
            if f"{c}.{k}" in set(exclude_fields or ()) or (exclude is not None and exclude(c, k, v)):
                continue
            out.append(scrub(line) if callable(scrub) else line)
        return out[:limit]


def test_recall_history_reads_a_held_value_before_the_address_is_scrubbed(tmp_path):
    """Battery Y9: a held bio quoting the street is current — checked first, then scrubbed."""
    bio = "editor; the kiosk code 10101 is ours"
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "address"): ADDRESS, ("root", "bio"): bio})
    idx = RR.owner_index(pm)
    led = _Ledger([("root", "bio", bio, f"- root.bio = {bio} — since 2026-12-01")])
    out = mem._recall_history_lines(led, pm, idx, False, "what is my bio", 8)
    assert len(out) == 1 and out[0].startswith("- root.bio = ") and "earlier" not in out[0]
    assert "10101" not in out[0]


def test_recall_history_without_an_index_shows_nothing(tmp_path):
    """Battery Y11: a profile with no index (nothing could be read) yields no line — never a crash."""
    pm = _profile(tmp_path, {("root", "name"): "Elena"})
    led = _Ledger([("root", "name", "Elena", "- root.name = Elena — since 2026-12-01")])
    assert mem._recall_history_lines(led, pm, None, False, "what is my name", 8) == []


def test_recall_history_shows_the_address_line_only_when_the_address_was_asked_for(tmp_path):
    """Battery Y12: an address-kind field opens with the address."""
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "address"): ADDRESS})
    idx = RR.owner_index(pm)
    led = _Ledger([("root", "address", ADDRESS, f"- root.address = {ADDRESS} — since 2026-12-01")])
    assert mem._recall_history_lines(led, pm, idx, False, "my address", 8, addr_open=False) == []
    assert mem._recall_history_lines(led, pm, idx, False, "my address", 8, addr_open=True) == [
        f"- root.address = {ADDRESS} — since 2026-12-01"]


def test_a_second_recall_in_the_request_keeps_what_the_first_opened():
    """Battery O2: what recall opened is the UNION over the request."""
    t = request_id_context.set("req-o2")
    try:
        mem._RECALL_OPENED.pop("req-o2", None)
        mem._remember_recall_opened({"root.address"}, True)
        mem._remember_recall_opened({"relationships.markos_description"}, False)
        assert mem._RECALL_OPENED["req-o2"] == (frozenset({"root.address", "relationships.markos_description"}), True)
    finally:
        mem._RECALL_OPENED.pop("req-o2", None)
        request_id_context.reset(t)


def test_only_the_naming_words_of_a_health_value_are_protected():
    """Battery E5/E6: common words ("seasonal", "daily") and words under 5 letters ("mild", "hay") protect nothing."""
    pats = EG.health_word_patterns("mild seasonal hay fever, cetirizine daily")

    def hit(text):
        return any(p.search(EG.fold(text)[0]) for p in pats)
    assert hit("fever remedies") and hit("cetirizine side effects")
    for text in ("seasonal menu", "hay bales for sale", "mild salsa recipe", "daily news"):
        assert not hit(text), text


def test_expand_withholds_a_street_shaped_line_while_the_profile_cannot_be_read(tmp_path):
    """Battery O3: with no stored value to compare, any line that could hold a street is withheld."""
    pm = _profile(tmp_path, {("root", "name"): "Elena", ("root", "address"): ADDRESS})
    pm.file_path.write_text('{"root": {"na')
    pm.load()
    gate, notes = mem._expand_gate(pm)
    assert gate("CONTEXT: send the parcel to Kaledonias 83 please").startswith("[withheld")
    assert gate("CONTEXT: the ferry leaves early") == "CONTEXT: the ferry leaves early"
    assert notes and "could not be read" in notes[0]
