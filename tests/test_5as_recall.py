"""§5AS — memory review 2026-12-27, the READ side (findings R1–R11): recall, hydration, the profile block, the
diary views of `introspect`, the past-conversation search.

Each test names the world in which it fails. All owner data is invented (Elena, her husband Markos, the dog Bruno,
"Kaledonias 83, Kalopetres 10101", the employer Orbitdata). No embedder, no model, no network: the vector store is
a stand-in that returns the rows a test gives it; the profile, the graph, the sessions and the diary are the real
stores in a temp dir.
"""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.core import sessions as SS
from ghost_agent.core.bus import MemoryBus, PROFILE_UNREAD_LINE
from ghost_agent.core.sessions import SessionStore
from ghost_agent.memory import recall_rules as RR
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.profile import PROFILE_UNREADABLE, ProfileMemory
from ghost_agent.selfhood.model import SelfModel
from ghost_agent.tools import introspect as INT
from ghost_agent.tools import memory as mem

ADDRESS = "Kaledonias 83, Kalopetres 10101"
DESCRIPTION = "tall, grey beard, round glasses"


class _Mem:
    def __init__(self, rows=(), identity=()):
        self.rows, self.identity = list(rows), list(identity)

    def search_advanced(self, query, limit=10, where=None, record_retrievals=True):
        return list(self.identity) if where == {"type": "identity"} else list(self.rows)

    def bump_retrievals(self, ids):
        pass

    def get_library(self):
        return []


def _row(score, text, typ="auto", ts="2026-11-08T10:00:00Z"):
    return {"id": f"{typ}-{score}-{len(text)}", "score": score, "text": text, "metadata": {"type": typ, "timestamp": ts}}


def _profile(tmp_path, extra=None):
    pm = ProfileMemory(tmp_path)
    fields = {("root", "name"): "Elena", ("root", "address"): ADDRESS, ("root", "location"): "Athens",
              ("root", "company"): "Orbitdata", ("relationships", "husband_name"): "Markos",
              ("pet", "dog_name"): "Bruno", ("relationships", "markos_description"): DESCRIPTION}
    fields.update(extra or {})
    for (cat, key), value in fields.items():
        pm.update(cat, key, value)
    return pm


def _sub(tmp_path, name):
    (tmp_path / name).mkdir()
    return tmp_path / name


def _corrupt(pm):
    Path(pm.file_path).write_text("{ not json", encoding="utf-8")
    return pm


def _recall(query, **kw):
    kw.setdefault("memory_system", _Mem())
    return str(asyncio.run(mem.tool_recall(query=query, **kw)))


def _hydrate(bus, query):
    return asyncio.run(bus.hydrate_context(query))


# ══ R3 — the home address opens by the exact forms only, at every site ══════

ADDR_MUST_NOT = [
    "what is my home wifi password?", "how do I get home from the airport?",
    "what did I say about the home office desk?", "what is the weather where I live?", "what is my house code?",
    "my home number", "my home city", "my house", "my home", "is the user live", "what is my home town?",
    "do I live far from the sea?", "how long have I lived at home?", "what is my home insurance number?",
    "when did I move house?", "where do I park near my house?", "my street parking permit",
    "what is my email address?", "is my address book synced?", "where does the user see live logs",
    "what is my home address validation regex?", "what is my home address for the courier?",
    "home address", "what is a postcode"]
#: opens the address FIELD and the notes that hold the address
ADDR_MUST_OPEN = [
    "what is my address?", "what is my home address?", "where do I live?", "user address", "user home address",
    "my address", "owner address", "address on file", "Where does the user live?", "the user's postcode",
    "Elena's home address", "my zip code", "user's house number", "do you remember my address?",
    "can you remind me of my home address again?", "do you know where I live?"]
#: opens the FIELD by its own name (§4YW: the field, not the notes)
ADDR_OPEN_BY_KEY = ["root.address", "user root.address"]


@pytest.mark.parametrize("query", ADDR_MUST_NOT)
def test_r3_the_predicate_does_not_open_on_a_shared_word(query):
    """World where it fails: `address_named` took any subset of the address nouns with one "core" noun, so "my
    home city", "my house code", "my home number" and "is the user live" all asked for the address."""
    assert not RR.address_named(query, {"elena"}), query


@pytest.mark.parametrize("query", ADDR_MUST_OPEN)
def test_r3_the_predicate_opens_on_the_exact_forms(query):
    """World where it fails: the narrowing takes a form that asks for the address with it."""
    assert RR.address_named(query, {"elena"}), query


def _address_world(tmp_path):
    pm = _profile(tmp_path)
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "LIVES_AT", "object": ADDRESS},
                    {"subject": "user", "predicate": "HAS_LOCATION", "object": "athens"}], raw=True)
    rows = [_row(0.20, f"The parcel for the home office went to {ADDRESS}."),
            _row(0.22, "The home wifi router sits by the airport window desk and gives the weather.")]
    sess = SimpleNamespace(search_messages=lambda q, n, exclude_session_id="": [
        {"text": f"my new place is {ADDRESS}", "role": "user", "title": "old chat", "session_id": "s-1",
         "updated_at": 0}])
    return pm, g, rows, sess


def _sites(tmp_path, query):
    """Every site that may open the address, asked the same query: name → did the street come out?"""
    pm, g, rows, sess = _address_world(tmp_path)
    idx = RR.owner_index(pm)
    return {
        "hidden_named": any(f.kind == "address" for f in idx.hidden_named(query)),
        "_on_demand_lines": any("Kaledonias" in ln for ln in mem._on_demand_lines(pm, query)),
        "address_asked": idx.address_asked(query),
        "recall field": "root.address: Kaledonias" in _recall(query, profile_memory=pm),
        "recall notes": "parcel for the home office" in _recall(query, profile_memory=pm, memory_system=_Mem(rows=rows)),
        "recall graph edge": "LIVES_AT" in _recall(query, profile_memory=pm, graph_memory=g),
        "recall past conversation": "my new place" in _recall(query, profile_memory=pm, session_store=sess),
        "hydration": "kaledonias" in _hydrate(MemoryBus(graph_memory=g, profile_memory=pm), query).lower(),
    }


@pytest.mark.parametrize("query", ADDR_MUST_NOT)
def test_r3_no_site_opens_the_address_on_a_question_about_something_else(tmp_path, query):
    """World where it fails: recall's first-person lookup matched any word of the key or a kind word (home, live →
    address) and `_addr_open` followed it: "what is my home wifi password?" printed `root.address` and the note
    that holds the street. A new site that judges the address by its own word rule fails here."""
    opened = {k for k, v in _sites(tmp_path, query).items() if v}
    assert not opened, (query, opened)


@pytest.mark.parametrize("query", ADDR_MUST_OPEN)
def test_r3_every_recall_site_opens_the_address_on_an_exact_form(tmp_path, query):
    """World where it fails: one site keeps a narrower rule than the others (the field opens and its notes do
    not), or the fix hides the address from the question that asks for it. Hydration never opens it."""
    got = _sites(tmp_path, query)
    assert not got.pop("hydration"), query
    got.pop("_on_demand_lines")          # the first-person lookup alone: a third-person form goes by `hidden_named`
    if not any(w in query.lower() for w in ("address", "live")):
        got.pop("recall graph edge")     # the graph finds the `LIVES_AT` edge by those kind words only
    assert all(got.values()), (query, {k for k, v in got.items() if not v})


@pytest.mark.parametrize("query", ADDR_OPEN_BY_KEY)
def test_r3_the_fields_own_name_opens_the_field_and_not_the_notes(tmp_path, query):
    """World where it fails: "root.address", the name the profile block prints, found nothing (the by-key form
    needed "user" in front); or the by-key form starts to bring the notes (§4YW)."""
    got = _sites(tmp_path, query)
    assert got["hidden_named"] and got["recall field"], query
    assert not got["recall notes"] and not got["hydration"], query


def test_r3_a_first_person_question_opens_only_through_the_one_predicate(tmp_path):
    """World where it fails: `_on_demand_lines` keeps its own word rule for the address."""
    pm = _profile(tmp_path)
    for q in ADDR_MUST_NOT:
        assert not any("Kaledonias" in ln for ln in mem._on_demand_lines(pm, q)), q
    for q in ("what is my address?", "what is my home address?", "where do I live?", "do you remember my address?"):
        assert any("Kaledonias" in ln for ln in mem._on_demand_lines(pm, q)), q


def test_r3_a_shared_word_gets_a_note_instead_of_the_address(tmp_path):
    """World where it fails: the address stops opening on "home"/"live" and nothing says it is on file, so the
    model answers "no address stored" (visible → hidden with no word)."""
    out = _recall("what is the weather where I live?", profile_memory=_profile(tmp_path))
    assert "kaledonias" not in out.lower() and "home address is on file and is NOT shown" in out
    assert "`user address`" in out
    assert "is NOT shown" not in _recall("what is my address?", profile_memory=_profile(_sub(tmp_path, "b")))
    assert "is NOT shown" not in _recall("what is my dog's name?", profile_memory=_profile(_sub(tmp_path, "c")))


def test_r3_a_kind_word_for_the_address_names_no_other_hidden_field(tmp_path):
    """World where it fails: "home" and "live" stand for the kind "address", and the first-person lookup matched
    that kind against every on-request key — "how do I get home from the airport?" printed `contact.email_address`."""
    pm = _profile(tmp_path, {("contact", "email_address"): "elena@example.org"})
    for q in ("how do I get home from the airport?", "what is the weather where I live?", "what is my home wifi password?"):
        assert not any("example.org" in ln for ln in mem._on_demand_lines(pm, q)), q
    assert any("elena@example.org" in ln for ln in mem._on_demand_lines(pm, "what is my email address?"))


def test_r3_an_address_field_opens_by_its_own_name_in_words(tmp_path):
    """World where it fails: only the general forms open an address field, so "what is my summer house address?"
    finds nothing for `root.summer_house_address`; or a one-word key ("home") opens on "my home".
    (r2: "mailing address" is a general form now, R2-M1; the example is a key that is none.)"""
    assert RR.address_named("what is my summer house address?", (), "summer_house_address")
    assert not RR.address_named("what is my summer house address?", ())
    assert not RR.address_named("what is my summer house key?", (), "summer_house_address")
    assert not RR.address_named("my home", (), "home")
    assert not RR.address_named("what is my work address?", (), "work_address")      # another kind of address


# ══ R2 — a hidden description opens by a describing FORM ════════════════════

DESC_MUST_NOT = [
    "what does my husband like?", "what does Markos like?", "look for Markos", "does Markos look ok",
    "what would Markos like for dinner", "Markos looks", "look at my husband", "what is my husband like",
    "things my husband likes", "look up Markos", "my husband", "Markos", "look what Markos would like",
    "look, does Markos like", "like Markos looks"]
DESC_MUST_OPEN = [
    "what does Markos look like", "what does my husband look like?", "describe the user's husband",
    "user husband description", "Markos appearance", "describe Markos", "my husband's appearance",
    "what does the user's husband look like", "Markos looks like what", "description of Markos",
    "describe my husband"]


@pytest.mark.parametrize("query", DESC_MUST_NOT)
def test_r2_like_and_look_alone_do_not_open_a_description(tmp_path, query):
    """World where it fails: `_DESC_NAMED` held "like", "look" and "looks" as single words, so "what does my
    husband like?" and "look for Markos" printed the husband's hidden physical description."""
    assert not RR.description_named(query, {"markos", "husband"}, {"elena"}), query
    assert "grey beard" not in _recall(query, profile_memory=_profile(tmp_path)), query


@pytest.mark.parametrize("query", DESC_MUST_OPEN)
def test_r2_the_describing_forms_still_open_it(tmp_path, query):
    """World where it fails: the narrowing takes "look like" (two words) or describe/description/appearance out."""
    assert RR.description_named(query, {"markos", "husband"}, {"elena"}), query
    assert "grey beard" in _recall(query, profile_memory=_profile(tmp_path)), query


def test_r2_the_owners_own_description_follows_the_same_forms():
    """World where it fails: "what does the user like" opens the owner's own description (no person word needed)."""
    for q in ("what does the user like", "user looks", "look at me", "what am I like"):
        assert not RR.description_named(q, (), {"elena"}), q
    for q in ("user description", "what does the user look like", "describe me", "my appearance"):
        assert RR.description_named(q, (), {"elena"}), q


# ══ R1 — an unreadable profile fails CLOSED on every read surface, and says so ═

def _r1_world(tmp_path):
    pm = _profile(tmp_path)
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "LIVES_AT", "object": ADDRESS},
                    {"subject": "user", "predicate": "HAS_EMPLOYER", "object": "kedros"},
                    {"subject": "user", "predicate": "WORKS_IN", "object": "athens"}], raw=True)
    rows = [_row(0.30, "User employer is Kedros", "identity"), _row(0.31, "The user plays chess on Fridays.")]
    return pm, g, rows


def _diary(tmp_path, turns):
    sm = SelfModel(root=tmp_path / "self")
    for i, (asked, answered) in enumerate(turns):
        sm.capture_turn(trajectory_id=f"t-{i}", user_request=asked, tool_names=["recall"], outcome="passed",
                        final_response=answered)
    return sm


def test_r1_healthy_profile_every_surface(tmp_path):
    """The healthy column of the table. World where it fails: the closed rule fires on a profile that reads."""
    pm, g, rows = _r1_world(tmp_path)
    block = pm.get_context_string()
    assert "- name: Elena" in block and PROFILE_UNREADABLE not in block and "Kaledonias" not in block
    out = _hydrate(MemoryBus(graph_memory=g, profile_memory=pm), "where do I work?")
    assert "athens" in out.lower() and "could not be read" not in out
    out = _recall("where do I work?", profile_memory=pm, graph_memory=g, memory_system=_Mem(identity=rows[:1], rows=rows))
    assert "root.company: Orbitdata" in out and "could not be read" not in out and "chess" in out
    sm = _diary(tmp_path, [("what is the ferry to Kos?", "The ferry leaves at nine.")])
    ctx = SimpleNamespace(profile_memory=pm)
    assert "ferry" in INT._overview_selfhood(sm, ctx) and "could not be read" not in INT._overview_selfhood(sm, ctx)
    pats, area = pm.egress_scrubber()
    assert pats and any(p.search("kaledonias 83") for p in pats)


def test_r1_unreadable_the_profile_block_says_so(tmp_path):
    """World where it fails: a corrupt profile file rendered "## Root: - name: User" — an empty profile, no word
    of a failure, and the model told the owner nothing was stored."""
    pm = _corrupt(_profile(tmp_path))
    block = pm.get_context_string()
    assert block == PROFILE_UNREADABLE and "name: User" not in block and "COULD NOT BE READ" in block
    assert pm.get_context_string(full=True) == PROFILE_UNREADABLE


def test_r1_unreadable_hydration_withholds_what_it_cannot_check(tmp_path):
    """World where it fails: `_current_visible_facts` returned the lines as they were on a read failure, so a
    legacy `LIVES_AT` street edge and a deleted `HAS_EMPLOYER` edge were put into the prompt."""
    pm, g, _ = _r1_world(tmp_path)
    _corrupt(pm)
    bus = MemoryBus(graph_memory=g, profile_memory=pm)
    out = _hydrate(bus, "where do I live and work, my home address and employer?")
    assert "kaledonias" not in out.lower() and "kedros" not in out.lower()
    assert PROFILE_UNREAD_LINE.format(n=2) in out
    kept = bus._current_visible_facts(["(User) -[WORKS_IN]-> (athens)", "(User) -[HAS_EMPLOYER]-> (kedros)",
                                       f"(User) -[LIVES_AT]-> ({ADDRESS.lower()})"])
    assert kept == ["(User) -[WORKS_IN]-> (athens)", PROFILE_UNREAD_LINE.format(n=2)]


def test_r1_unreadable_recall_withholds_mirrors_and_says_so(tmp_path):
    """World where it fails: the stale check was skipped when the index was None, so recall listed `User employer
    is Kedros` (deleted from the profile) under the owner's profile facts, and showed the `LIVES_AT` street edge."""
    pm, g, rows = _r1_world(tmp_path)
    _corrupt(pm)
    out = _recall("where do I live and work?", profile_memory=pm, graph_memory=g,
                  memory_system=_Mem(identity=rows[:1], rows=rows))
    assert "kedros" not in out.lower() and "kaledonias" not in out.lower()
    assert "the profile lookup failed" in out and "cannot be checked against it" in out
    assert "chess" in out                                       # a loose note with no street is still served


def test_r1_unreadable_the_overview_and_the_diary_hold_back_and_say_so(tmp_path):
    """World where it fails: `_holds_hidden_value` hides nothing when the profile cannot answer, so the overview's
    "lately" lines and `introspect recall` printed a street the gate could no longer recognise, silently."""
    pm = _corrupt(_profile(tmp_path))
    sm = _diary(tmp_path, [("send the parcel to Kaledonias 83, Kalopetres 10101", "Sent."),
                           ("what is the ferry to Kos?", "The ferry leaves at nine.")])
    ctx = SimpleNamespace(profile_memory=pm)
    over = INT._overview_selfhood(sm, ctx)
    assert "kaledonias" not in over.lower() and "ferry" in over and "profile could not be read" in over
    out = INT._render_recall(sm, "parcel ferry", 5, profile_memory=pm)
    assert "kaledonias" not in out.lower() and "profile could not be read" in out
    # nothing street-shaped to hold back: the rows shown were still not checked, and that is said
    calm = _diary(_sub(tmp_path, "calm"), [("what is the ferry to Kos?", "The ferry leaves at nine.")])
    assert "these rows were not checked against it" in INT._render_recall(calm, "ferry", 5, profile_memory=pm)
    assert "not checked" not in INT._render_recall(calm, "ferry", 5, profile_memory=_profile(_sub(tmp_path, "ok")))


def test_r1_unreadable_the_scrubber_keeps_the_last_good_patterns(tmp_path, monkeypatch):
    """World where it fails: `egress_scrubber()` built its patterns from the default profile a failed load
    serves — no patterns, so an outbound search carried the street while the file was unreadable."""
    from ghost_agent.memory.egress import scrub_tool_args
    pm = _profile(tmp_path)
    ctx = SimpleNamespace(profile_memory=pm, egress_profile=None)
    args, changed = scrub_tool_args("web_search", {"query": "pizza near Kaledonias 83"}, ctx)
    assert changed and "Kaledonias" not in json.dumps(args)
    _corrupt(pm)
    args, changed = scrub_tool_args("web_search", {"query": "pizza near Kaledonias 83"}, ctx)
    assert changed and "Kaledonias" not in json.dumps(args)
    # never read well in this process: nothing to keep — it is said (WARNING), not silent
    seen = []
    monkeypatch.setattr("ghost_agent.memory.profile.pretty_log", lambda *a, **k: seen.append((a, k)))
    fresh = ProfileMemory(tmp_path)
    assert fresh.egress_scrubber() == ([], "nearby")
    assert any("NOT masked" in str(a) and k.get("level") == "WARNING" for a, k in seen)


@pytest.mark.parametrize("line,held", [
    ("(User) -[HAS_EMPLOYER]-> (kedros)", True), ("User employer is Kedros", True),
    (f"(User) -[LIVES_AT]-> ({ADDRESS})", True), ("send it to Kaledonias 83 please", True),
    ("(petros) -[IS_SON_OF]-> (User) -[HAS_COMPANY]-> (orbitdata)", True),
    ("(User) -[WORKS_IN]-> (athens)", False), ("The user plays chess on Fridays.", False)])
def test_r1_the_closed_rule_alone(line, held):
    """World where it fails: only street-shaped loose rows were held back; a mirror row or edge went through."""
    assert RR.unverifiable_without_profile(line) is held


# ══ R5 — the hidden rule reads the CURRENT value, never the stamped item ═════

def _moved_profile(tmp_path):
    """`root.location` is Athens now; the value BEFORE it was a street."""
    pm = ProfileMemory(tmp_path)
    Path(pm.file_path).write_text(json.dumps({"root": {
        "name": "Elena",
        "location": {"v": "Athens", "as_of": "2026-12-01T10:00:00Z", "previous": ADDRESS},
        "hobbies": [{"v": "chess", "as_of": "2026-12-01T10:00:00Z", "previous": "Kaledonias 83"}]}}), encoding="utf-8")
    return pm


def test_r5_a_harmless_value_is_not_hidden_for_what_it_replaced(tmp_path):
    """World where it fails: `_context_string` passed the raw stamped item to `is_on_demand`, which read the whole
    dict as text — "Athens" left the prompt because its `previous` was street-shaped, while `owner_index` called
    it visible: the prompt said "on request", recall said "Athens"."""
    pm = _moved_profile(tmp_path)
    block = pm.get_context_string()
    assert "- location: Athens" in block and "chess" in block
    assert "root.location" not in block                       # not listed among the on-request fields
    assert "Kaledonias" not in block
    idx = RR.owner_index(pm)
    loc = next(f for f in idx.fields if f.ident == "root.location")
    assert not loc.hidden and loc.visible_values == ["Athens"]
    out = _recall("what is my location?", profile_memory=pm)
    assert "root.location: Athens" in out and "kaledonias" not in out.lower()


@pytest.mark.parametrize("item,hidden", [
    ({"v": "Athens", "as_of": "2026-12-01T10:00:00Z", "previous": ADDRESS}, False),
    ({"v": ADDRESS, "as_of": "2026-12-01T10:00:00Z", "previous": "Athens"}, True),
    ("Athens", False), (ADDRESS, True),
    ([{"v": "Athens", "previous": ADDRESS}], False), ([{"v": ADDRESS, "previous": "Athens"}], True)])
def test_r5_the_rule_itself_unwraps(tmp_path, item, hidden):
    """World where it fails: any caller that hands `is_on_demand` a stored item (not only the profile block)."""
    assert ProfileMemory(tmp_path).is_on_demand("root", "location", value=item) is hidden


# ══ R6 — a cut list says so; the profile's own list is the truth ═════════════

HOBBIES = ["chess", "sailing", "pottery", "running", "baking", "birdwatching", "kitesurfing", "woodwork"]


def _hobby_profile(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    Path(pm.file_path).write_text(json.dumps({"root": {"name": "Elena"}, "interests": {"hobbies": HOBBIES}}),
                                  encoding="utf-8")
    return pm


def test_r6_a_list_field_is_whole_with_or_without_mirror_rows(tmp_path):
    """World where it fails: with mirror rows the six-row cap cut `interests.hobbies` at six values and nothing
    said two were missing; without rows the whole list came. The owner has eight hobbies either way."""
    pm = _hobby_profile(tmp_path)
    mirrors = [_row(0.40 + i / 100, f"User interests_hobbies is {h}", "identity") for i, h in enumerate(HOBBIES)]
    with_rows = _recall("what are my hobbies?", profile_memory=pm, memory_system=_Mem(identity=mirrors))
    without = _recall("what are my hobbies?", profile_memory=pm)
    for h in HOBBIES:
        assert h in with_rows.split("### OTHER")[0], h
        assert h in without, h
    assert "interests.hobbies (the rest of this list): kitesurfing; woodwork" in with_rows


def test_r6_a_field_with_no_room_left_is_named(tmp_path):
    """World where it fails: the loop stopped at six lines and the seventh field vanished without a word."""
    pm = ProfileMemory(tmp_path)
    for i in range(8):
        pm.update("pet", f"dog_{i}_name", f"Bruno{i}")
    out = _recall("what are my dog names?", profile_memory=pm)
    assert out.count("pet.dog_") >= 8 and "+2 more stored field(s)" in out


def test_r6_a_cut_value_list_says_what_is_missing():
    """World where it fails: the text was cut at 400 characters with no mark."""
    vals = [f"value number {i} " + "x" * 60 for i in range(12)]
    got = RR.cut_values(vals)
    assert got.endswith("more value(s) not shown)") and "value number 0 " in got and "value number 11" not in got
    shown = got.count("value number")
    assert f"(+{12 - shown} more value(s) not shown)" in got
    assert RR.cut_values(["a", "b"]) == "a; b"
    assert RR.cut_values(["y" * 500]).endswith("… (cut: 100 more characters)")
    assert RR.cut_values([]) == ""


def test_r6_an_on_request_value_is_cut_with_a_mark(tmp_path):
    """World where it fails: `[:400]` on the on-request lines — a long description read as complete."""
    pm = _profile(tmp_path, {("relationships", "markos_description"): "tall, " + "very " * 100 + "kind"})
    for q in ("describe my husband", "what does my husband look like?"):      # by name; the first-person lookup
        out = _recall(q, profile_memory=pm)
        assert "relationships.markos_description: tall, very" in out and "more characters)" in out, q


# ══ R7 — a noun phrase about the owner reaches the visible field ═════════════

@pytest.mark.parametrize("query,line", [
    ("my dog's name", "pet.dog_name: Bruno"), ("Elena dog name", "pet.dog_name: Bruno"),
    ("Elena's dog name", "pet.dog_name: Bruno"), ("my company", "root.company: Orbitdata"),
    ("our dog's name", "pet.dog_name: Bruno"), ("what is my dog's name?", "pet.dog_name: Bruno")])
def test_r7_a_noun_phrase_finds_what_the_question_finds(tmp_path, query, line):
    """World where it fails: recall treated only a QUESTION as being about the owner, so "what is my dog's name?"
    returned the field and "my dog's name" / "Elena dog name" returned nothing."""
    assert line in _recall(query, profile_memory=_profile(tmp_path)), query


@pytest.mark.parametrize("query", [
    "my home", "my husband", "my husband's name", "Elena husband", "my house number plate", "my Markos notes",
    "my home wifi", "our home", "Elena home town", "my look", "my husband likes", "my husband looks like a bear",
    "my husband's description of the trip"])
def test_r7_a_noun_phrase_opens_no_hidden_field(tmp_path, query):
    """World where it fails: the widening carries over to the on-request lookup and a noun phrase that names a
    person or "home" prints the description or the street."""
    out = _recall(query, profile_memory=_profile(tmp_path))
    assert "kaledonias" not in out.lower() and "grey beard" not in out, query


@pytest.mark.parametrize("query,yes", [
    ("my dog's name", True), ("our car", True), ("Elena dog name", True), ("Elena's dog", True),
    ("dog name", False), ("the name of my dog", False), ("Markos dog name", False), ("my", False),
    ("myself", False), ("postgres user home directory", False), ("user dog name", False), ("mystery novel", False),
    ("is my dog ok", False), ("Elena", False)])
def test_r7_the_phrase_rule_alone(query, yes):
    """World where it fails: the head-of-phrase rule becomes "any my anywhere" (or stops seeing the owner's name)."""
    assert RR.owner_noun_phrase(query, {"elena"}) is yes


# ══ R8 — the past-conversation search ═══════════════════════════════════════

def _store(tmp_path, turns):
    st = SessionStore(tmp_path / "sessions")
    for sid, said, reply in turns:
        st.append_turn(sid, [{"role": "user", "content": said}], reply)
    return st


SHORT_TURNS = [("11111111-1111-4111-8111-111111111111", "my car makes a grinding noise when I brake", "Take it in."),
               ("22222222-2222-4222-8222-222222222222", "the BMW needs new tyres before winter", "Noted."),
               ("33333333-3333-4333-8333-333333333333", "Bruno the dog goes to the vet on Friday", "I will remind you."),
               ("44444444-4444-4444-8444-444444444444", "the tax return is due in June this year", "Understood."),
               ("55555555-5555-4555-8555-555555555555", "we watched the cartoon about a scared kitten and dogma", "Nice.")]


@pytest.mark.parametrize("query,sid", [
    ("what did I say about my car?", "1111"), ("BMW", "2222"), ("the dog", "3333"), ("vet", "3333"),
    ("tax", "4444"), ("my car's noise", "1111"), ("dog vet", "3333"), ("TAX", "4444"), ("car", "1111"),
    ("the bmw tyres", "2222")])
def test_r8_a_short_word_finds_its_conversation(tmp_path, query, sid):
    """World where it fails: every term of three letters or fewer was dropped, so "car", "BMW", "dog", "vet" and
    "tax" matched nothing — the commonest nouns of the owner's life."""
    hits = _store(tmp_path, SHORT_TURNS).search_messages(query, 5)
    assert hits and hits[0]["session_id"].startswith(sid), (query, hits)


@pytest.mark.parametrize("query", [
    "car wash", "the", "did you say", "how are you", "why not", "who was she", "any", "cat", "ai", "is it on",
    "dog food", "vets", "PC", "bmw car"])
def test_r8_a_short_word_matches_whole_words_only(tmp_path, query):
    """World where it fails: short terms match inside words ("car" in "cartoon", "dog" in "dogma") or the small
    words of any sentence become terms and every conversation matches."""
    st = _store(tmp_path, SHORT_TURNS + [("88888888-8888-4888-8888-888888888888",
                                          "a cartoon toon about dogma, the vetting of a taxi and scared cattle", "Ok.")])
    assert st.search_messages(query, 5) == [], query


def test_r8_the_search_terms_alone():
    assert SS._search_terms("what did I say about my car?") == {"car"}
    assert SS._search_terms("AI and TV and my PC") == {"ai", "tv", "pc"}
    assert SS._search_terms("is it on my tv") == set()
    assert SS._search_terms("the dog's vet, the BMW") == {"dog", "vet", "bmw"}
    assert SS._search_terms("kubernetes deployment") == {"kubernetes", "deployment"}


def test_r8_a_failed_search_is_said(tmp_path, monkeypatch):
    """World where it fails: `search_messages` answered [] for an error, so recall's failure note never fired and
    a broken session store read as "nothing was said"."""
    st = _store(tmp_path, SHORT_TURNS)
    monkeypatch.setattr(st, "list", lambda *a, **k: (_ for _ in ()).throw(OSError("disk offline")))
    st._list_memo = (0.0, [])
    assert st.search_messages("grinding noise", 5) == []            # the fail-safe form still never raises
    with pytest.raises(OSError):
        st.search_messages_strict("grinding noise", 5)
    out = _recall("grinding noise", session_store=st)
    assert "the past-conversation lookup failed this time" in out


def test_r8_a_line_is_dated_as_what_it_is(tmp_path):
    """World where it fails: "[last active 2026-12-27 · …]" in front of a line said weeks earlier read as the day
    it was said."""
    st = _store(tmp_path, SHORT_TURNS)
    day = time.strftime("%Y-%m-%d")
    assert f"[said {day} · " in _recall("grinding noise", session_store=st)     # §5BL: the store knows it now
    for f in st.root.glob("*.json"):                                             # one stored before that
        d = json.loads(f.read_text())
        d["messages"] = [{k: v for k, v in m.items() if k != "at"} for m in d["messages"]]
        f.write_text(json.dumps(d))
    out = _recall("grinding noise", session_store=st)
    assert f"[conversation last active {day}, the line itself is undated · " in out
    said = SimpleNamespace(search_messages=lambda q, n, exclude_session_id="": [
        {"text": "my car makes a grinding noise", "role": "user", "title": "car", "session_id": "s-1",
         "updated_at": time.time(), "said_at": time.mktime((2026, 11, 3, 12, 0, 0, 0, 0, -1))}])
    assert "[said 2026-11-03 · car]" in _recall("grinding noise", session_store=said)


def test_r8_a_past_line_with_a_removed_value_says_so(tmp_path):
    """World where it fails: after the owner deleted their employer, the old "I work at Orbitdata now" line was
    printed with no word that the profile no longer says so."""
    pm = _profile(tmp_path)
    st = _store(tmp_path, [("66666666-6666-4666-8666-666666666666", "I work at Orbitdata now, in the data team",
                            "Good to know."),
                           ("77777777-7777-4777-8777-777777777777", "the data team lunch is on Friday", "Noted.")])
    before = _recall("data team", profile_memory=pm, session_store=st)
    assert "Orbitdata now" in before and "since removed or replaced" not in before
    assert "Removed" in pm.delete("root", "company")
    after = _recall("data team", profile_memory=pm, session_store=st)
    line = next(ln for ln in after.splitlines() if "Orbitdata now" in ln)
    assert 'since removed or replaced in the profile (root.company "Orbitdata")' in line and "PAST" in line
    assert "since removed" not in next(ln for ln in after.splitlines() if "lunch" in ln)


def test_r8_a_replaced_value_is_past_and_a_held_one_is_not(tmp_path):
    """World where it fails: only deletions are known as past, or a value another field still holds is marked."""
    pm = _profile(tmp_path)
    pm.update("root", "company", "Kedros")
    idx = RR.owner_index(pm)
    assert idx.past_values_in("I work at Orbitdata now") == [("root.company", "Orbitdata")]
    assert idx.past_values_in("I work at Kedros now") == []
    assert idx.past_values_in("the orbitdatabase is down") == []           # whole words
    pm.update("work", "client", "Orbitdata")
    assert RR.owner_index(pm).past_values_in("I work at Orbitdata now") == []


# ══ R4 — the diary views of introspect ══════════════════════════════════════

def _diary_world(tmp_path):
    pm = _profile(tmp_path)
    sm = _diary(tmp_path, [
        ("what is my home address?", f"Your home address is {ADDRESS}."),
        ("where do I work?", "You work at Orbitdata, in the data team."),
        ("what does Markos look like?", "He is tall, with a grey beard and round glasses."),
        ("what is the ferry to Kos?", "The ferry leaves at nine.")])
    return pm, sm, SimpleNamespace(profile_memory=pm, memory_system=None)


def _views(sm, ctx):
    pm = ctx.profile_memory
    return {"recall": INT._render_recall(sm, "home address work Markos ferry", 10, profile_memory=pm),
            "recent": INT._render_recent(sm, 10, profile_memory=pm),
            "summary": INT._render_summary(sm, ctx, public=False),
            "overview": INT._overview_selfhood(sm, ctx, public=False)}


def test_r4_no_diary_view_serves_a_hidden_value(tmp_path):
    """World where it fails: `introspect(action="recall")` and `"recent"` printed the diary rows with no gate —
    the answer that quoted the street address, the answer that described the husband. Only the overview's
    "earlier in that conversation" lines had one. A new diary view that formats rows itself fails here."""
    pm, sm, ctx = _diary_world(tmp_path)
    for name, out in _views(sm, ctx).items():
        assert "kaledonias" not in out.lower() and "grey beard" not in out, name
        assert "ferry" in out, name                                   # the rest is still told
        assert "left out: they hold a value the profile shows only on request" in out, name


def test_r4_through_the_tool(tmp_path):
    """World where it fails: the tool does not hand the profile to the views (the gate is there and never runs)."""
    pm, sm, ctx = _diary_world(tmp_path)
    for action, kw in (("recall", {"query": "home address"}), ("recent", {})):
        out = str(asyncio.run(INT.tool_introspect(action=action, self_model=sm, context=ctx, **kw)))
        assert "kaledonias" not in out.lower() and "left out" in out, action


def test_r4_a_removed_value_is_marked_as_past(tmp_path):
    """World where it fails: after the employer was deleted, the diary's "You work at Orbitdata" came back as what
    I know."""
    pm, sm, ctx = _diary_world(tmp_path)
    assert "since removed or replaced" not in _views(sm, ctx)["recall"]
    assert "Removed" in pm.delete("root", "company")
    for name, out in _views(sm, ctx).items():
        assert 'since removed or replaced in the profile (root.company "Orbitdata")' in out, name
        assert "PAST, not the current value" in out, name


def test_r4_a_replaced_address_is_still_hidden(tmp_path):
    """World where it fails: the gate knows the CURRENT street only, so after a move the diary prints the old one."""
    pm, sm, ctx = _diary_world(tmp_path)
    pm.update("root", "address", "Thiseos 12, Marousi 15124")
    for name, out in _views(sm, ctx).items():
        assert "kaledonias" not in out.lower(), name


def test_r4_a_failed_read_says_it_failed(tmp_path, monkeypatch):
    """World where it fails: `recall_relevant` swallowed the error and the tool answered "Nothing in my past
    matches" over a diary it could not read."""
    pm, sm, ctx = _diary_world(tmp_path)
    monkeypatch.setattr(sm.autobio, "search_my_past", lambda *a, **k: (_ for _ in ()).throw(OSError("disk offline")))
    out = str(asyncio.run(INT.tool_introspect(action="recall", query="ferry", self_model=sm, context=ctx)))
    assert "Nothing in my past" not in out and "Could not search the autobiographical log" in out
    assert "not evidence that nothing matches" in out


def test_r4_nothing_to_show_is_not_nothing_found(tmp_path):
    """World where it fails: every match is withheld and the answer reads "nothing matches"."""
    pm, sm, ctx = _diary_world(tmp_path)
    out = INT._render_recall(sm, "home address", 1, profile_memory=pm)
    assert "that I can show" in out and "left out" in out and "kaledonias" not in out.lower()


# ══ R10 — fact-history hydration runs the hidden pass ════════════════════════

def test_r10_a_replaced_street_is_not_hydrated_from_the_history(tmp_path, monkeypatch):
    """World where it fails: the history tier scrubbed with the CURRENT address patterns only; the line of
    another field that quoted the street the owner lived at BEFORE was put into the prompt, while recall (which
    runs `hidden_hits`) withheld it."""
    from ghost_agent.memory.fact_ledger import FactLedger
    monkeypatch.setenv("GHOST_FACT_HISTORY", "1")
    led = FactLedger(tmp_path)
    pm = ProfileMemory(tmp_path)
    pm.ledger = led
    pm.update("root", "name", "Elena")
    pm.update("root", "address", ADDRESS)
    pm.update("root", "address", "Thiseos 12, Marousi 15124")
    pm.update("root", "bio", "nurse, lived at Kaledonias 83 for ten years")
    pm.update("root", "motto", "slow and steady")
    bus = MemoryBus(profile_memory=pm, fact_ledger=led)
    texts = " | ".join(o["text"] for o in asyncio.run(bus._fetch_history("what is my bio and my motto?")))
    assert "slow and steady" in texts                                  # the tier still answers
    assert "kaledonias" not in texts.lower()
    out = _recall("what is my bio and my motto?", profile_memory=pm, fact_ledger=led)
    assert "kaledonias" not in out.lower()                             # recall, the reference, agrees


# ══ R11 — one key normaliser for the mirror map and the edge name ═══════════

def test_r11_a_field_whose_key_has_a_space_is_judged(tmp_path):
    """World where it fails: the mirror map was keyed "shoe size" and the edge carries `shoe_size`, so the stale
    rule never judged the field: after the value changed, the old edge was served as current."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "shoe size", "39")
    idx = RR.owner_index(pm)
    assert idx.edge_is_stale("(User) -[HAS_SHOE_SIZE]-> (43)")
    assert not idx.edge_is_stale("(User) -[HAS_SHOE_SIZE]-> (39)")
    assert idx.row_is_stale("User shoe size is 43") and not idx.row_is_stale("User shoe size is 39")
    g = GraphMemory(tmp_path)
    g.add_triplets([{"subject": "user", "predicate": "HAS_SHOE_SIZE", "object": "43"},
                    {"subject": "user", "predicate": "HAS_SHOE_SIZE", "object": "39"}], raw=True)
    out = _hydrate(MemoryBus(graph_memory=g, profile_memory=pm), "what is my shoe size?")
    assert "(39)" in out and "(43)" not in out


def test_r11_a_removed_field_with_a_space_is_known_as_removed(tmp_path):
    """World where it fails: the removal archive is read under another spelling than the edge."""
    pm = ProfileMemory(tmp_path)
    pm.update("health", "blood type", "A+")
    assert "Removed" in pm.delete("health", "blood type")
    idx = RR.owner_index(pm)
    assert idx.edge_is_stale("(User) -[HAS_HEALTH_BLOOD_TYPE]-> (a+)")
    pm.update("health", "blood type", "0-")
    idx = RR.owner_index(pm)
    # a row written before the names were qualified is read by the bare key, in the same spelling
    assert not idx.row_is_stale("User blood type is 0-") and idx.row_is_stale("User blood type is A+")
    # r2 (R2-m4): each space is one "_", as the graph writes the predicate (was: collapsed, a name nothing wrote)
    assert RR.mirror_key(" Shoe  Size ") == "shoe__size" and RR.mirror_key("Shoe Size") == "shoe_size"
    assert RR.parse_owner_edge("(User) -[HAS_SHOE_SIZE]-> (39)")[0] == RR.parse_owner_row("User shoe size is 39")[0]


# ════════════════════════════════════════════════════════════════════════════
# ROUND 2 — defects inside the round-1 fixes (R2-M1 … R2-m6, the unmaskable scrubber)
# ════════════════════════════════════════════════════════════════════════════

# ══ R2-M1 — the ordinary address questions the narrowing lost ════════════════

R2_ADDR_LOST = [
    "where do I live exactly?", "what is my address, I need it for a form", "where is my home?",
    "where is my house?", "what is my mailing address?", "what is my delivery address?",
    "what is my shipping address?", "I forgot my address, what is it?", "what address do you have for me?",
    "do you have my address?", "what is my home address and my postcode?", "what is the address of my house?",
    "user residence address", "user's home", "user home street", "user's home address (street, number, postcode)",
    "what is my address and my email?", "where am I living?", "πού μένω;", "ποια είναι η διεύθυνσή μου;"]
#: near misses of the forms above: each shares their words and asks for something else
R2_ADDR_MUST_NOT = [
    "where is my home office?", "where is my house key?", "what is the weather, where I live?",
    "user table has an address column, where does it live", "what is my mailing list?",
    "do I have an address book?", "I forgot my home wifi password, what is it?",
    "what is my house and my car worth?", "user home directory", "what address do you have for the museum?",
    "my delivery address book", "where is my home town?", "our home", "the weather where I live exactly",
    "I forgot where I parked, near my house", "user's home office", "where am I?",
    "do you have my email address?", "where is the user's house key", "home street food",
    "what is the delivery address of the parcel?", "what is my shipping address format?", "πού μένει ο Μάρκος;",
    "home", "where is the house?", "the house address"]


@pytest.mark.parametrize("query", R2_ADDR_LOST)
def test_r2m1_an_ordinary_address_question_opens_at_every_site(tmp_path, query):
    """World where it fails: the exact-form rule knows eleven forms and no clause, so "what is my address, I need
    it for a form", "where is my home?" and "do you have my address?" get a note (or "not stored") in place of the
    address the owner asked for."""
    got = _sites(tmp_path, query)
    assert not got.pop("hydration"), query
    got.pop("_on_demand_lines")            # the first-person lookup alone: a third-person form goes by `hidden_named`
    got.pop("recall graph edge")           # found by the graph's own kind words
    assert all(got.values()), (query, {k for k, v in got.items() if not v})
    if RR.first_person_in(query):
        assert any("Kaledonias" in ln for ln in mem._on_demand_lines(_profile(_sub(tmp_path, "fp")), query)), query


@pytest.mark.parametrize("query", R2_ADDR_MUST_NOT)
def test_r2m1_the_wider_forms_open_nothing_on_a_near_miss(tmp_path, query):
    """World where it fails: the new forms are taken as words again ("home" with "where", "have", a clause that
    only holds "where I live") and a question about something else prints the street."""
    opened = {k for k, v in _sites(tmp_path, query).items() if v}
    assert not opened, (query, opened)


# ══ ROUND 3 (T3-B4, T3-m6, T3-m7) — the part-by-part pass of the address question ══════════════════════════════

#: a part of the query holds a word that names other things too, or the address shares its clause with
#: something else, or the query asks whether the owner IS at home: none of these asks for the street
R3_ADDR_MUST_NOT = [
    # T3-B4: zip, street, residence, house number in one part of a query
    "my zip and my tar", "my zip, and the tar archive", "is the zip saved, and the tar?",
    "what is in my zip, and my tar archive?", "my street and the noise at night", "my street and my neighbours",
    "my street, is it one way?", "my street: any roadworks planned?", "what is on my street, and is there a bakery?",
    "my house number and the bins schedule", "is my house number, 14, lucky?", "my residence and tax status",
    "forget my address, and my street", "did you get my zip?",
    # T3-B4: the address and something else share one clause
    "my address and my signature were forged", "my address and my signature leaked",
    "my shipping address and billing address are different, why does the shop complain?",
    "my home address and my work address are far apart, how long is the commute?",
    "what is my address and how far is the airport?",
    # T3-m6: is the owner at home
    "is the user at home now", "does the user have a home?", "is the user at home", "is the user home",
    "user at home", "is Elena home?", "is Elena at home", "is the owner home",
    # T3-m7: the bare form takes an owner word only from a list of the owner's own fields
    "my husband, his address", "what is my wifi password, and the postcode",
    "what is my dentist's name, address and phone", "shipping address, my order and the tracking number",
    "find me a dentist in Kos: name, address and phone", "tell me the capital of Peru, address",
    "the address, my name", "tell me a joke, the address"]
R3_ADDR_MUST_OPEN = [
    "what is my name, address and email", "what is my name, address and email?", "my name and address",
    "user name, address and email", "user's name, address, phone number", "my name, address, email and phone",
    "user name, the address and the email", "what is my email, postcode",
    "what is my home address and my postcode?", "what is my home address and my postal code?",
    "what is my address and my house number?", "my address and zip code",
    "what is my address and my email?", "what is my address, I need it for a form",
    "user's home address (street, number, postcode)", "user's address and postcode",
    # the whole-query forms are as they were
    "my zip", "my zip code", "user zip", "my street", "user street", "my residence", "my house number",
    "user's home", "user home", "the user's home?", "owner home", "Elena's home", "where is my home?"]


@pytest.mark.parametrize("query", R3_ADDR_MUST_NOT)
def test_t3b4_a_part_of_a_query_about_something_else_opens_the_address_at_no_site(tmp_path, query):
    """World where it fails: the part-by-part pass splits on "and" like on a comma and takes every address form
    (zip, street, residence, house number), or "user … home" is judged with the filler taken out: "my zip and my
    tar", "my address and my signature were forged" and "is the user at home now" print the street."""
    assert not RR.address_named(query, {"elena"}), query
    opened = {k for k, v in _sites(tmp_path, query).items() if v}
    assert not opened, (query, opened)


@pytest.mark.parametrize("query", R3_ADDR_MUST_OPEN)
def test_t3m7_a_list_of_the_owners_fields_and_the_whole_query_forms_still_open(query):
    """World where it fails: the narrowing takes the questions that DO ask with it — a list of the owner's own
    fields ("what is my name, address and email": its part "address" has no owner word of its own), two address
    forms joined by "and", or a bare zip / street / "user's home" as the whole query."""
    assert RR.address_named(query, {"elena"}), query


@pytest.mark.parametrize("query", ["what is my name, address and email", "what is my home address and my postcode?",
                                   "user name, address and email", "my name and address"])
def test_t3m7_a_list_of_the_owners_fields_opens_the_address_field_in_recall(tmp_path, query):
    """World where it fails: the predicate opens and a site keeps its own narrower rule: the field is asked for
    by name in a list and recall answers with the note in place of the address."""
    pm, _g, _rows, _sess = _address_world(tmp_path)
    assert any(f.kind == "address" for f in RR.owner_index(pm).hidden_named(query)), query
    assert "root.address: Kaledonias" in _recall(query, profile_memory=pm), query


def _work_profile(tmp_path):
    return _profile(tmp_path, {("root", "work_address"): "Mandraki Port Office 4",
                               ("contact", "email"): "elena@example.org"})


@pytest.mark.parametrize("query", R2_ADDR_LOST + ADDR_MUST_OPEN + ADDR_MUST_NOT + R2_ADDR_MUST_NOT + [
    "what was my previous address?", "my address"])
def test_r2m1_another_kind_of_address_is_never_the_answer_to_a_home_address_question(tmp_path, query):
    """World where it fails: an on-request field of another kind (`work_address`) opened on the bare word
    "address", so with the home address closed "what is my mailing address?" printed the WORK address alone."""
    pm = _work_profile(tmp_path)
    assert not any("Mandraki" in ln for ln in mem._on_demand_lines(pm, query)), query
    assert "Mandraki" not in _recall(query, profile_memory=pm), query


@pytest.mark.parametrize("query", ["what is my work address?", "my work address", "user work address"])
def test_r2m1_another_kind_of_address_opens_on_its_own_qualifier(tmp_path, query):
    """World where it fails: the fix closes `work_address` for the question that names it."""
    out = _recall(query, profile_memory=_work_profile(tmp_path))
    assert "root.work_address: Mandraki Port Office 4" in out and "Kaledonias" not in out, query


@pytest.mark.parametrize("query", ["which town is my home in?", "what is the weather where I live?",
                                   "user home location", "user address details", "where is the user's house key"])
def test_r2m1_a_question_that_touches_the_closed_address_gets_the_note_and_no_not_stored(tmp_path, query):
    """World where it fails: only a first-person question got the note, and beside a closed address recall said
    "No profile field matches this… Say that it is not stored" (third person: no hint at all)."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "address", ADDRESS)
    out = _recall(query, profile_memory=pm)
    assert "kaledonias" not in out.lower(), query
    if "house key" in query:                 # "house" is no word for the address: no note, as before
        assert "is NOT shown" not in out
        return
    assert "home address is on file and is NOT shown" in out and "`user address`" in out, query
    assert "No profile field matches" not in out and "no profile field matches it" not in out, query
    assert "Say that it is not stored" not in out, query


def test_r2m1_no_note_without_an_address_on_file(tmp_path):
    """World where it fails: the note is given whenever the query shares a word with "address", so a profile
    that holds NO address announces one ("the owner's home address is on file")."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "company", "Orbitdata")
    for q in ("what is the weather where I live?", "which town is my home in?", "user home location"):
        assert "on file" not in _recall(q, profile_memory=pm), q
    # …and an address that WAS opened is not announced as "not shown"
    pm.update("root", "address", ADDRESS)
    assert "is NOT shown" not in _recall("where is my home?", profile_memory=pm)


def test_r2m6_an_address_field_opens_by_its_own_name_for_the_third_person_too(tmp_path):
    """World where it fails: `hidden_named` judges the general forms only, so the model's keyword query for a
    field with its own name ("user summer house address") finds nothing (the first-person lookup alone knew it)."""
    pm = _profile(tmp_path, {("root", "summer_house_address"): "Lindou 4, Pefki 85107"})
    idx = RR.owner_index(pm)
    assert [f.ident for f in idx.hidden_named("user summer house address")] == ["root.summer_house_address"]
    assert idx.address_asked("the user's summer house address")
    out = _recall("user summer house address", profile_memory=pm)
    assert "root.summer_house_address: Lindou 4" in out and "Kaledonias" not in out
    assert "is NOT shown" not in out       # an address WAS asked for and given: no note about the other one
    # not the "user <key>" form (`_by_its_key`): the question about the owner, whose words are the key's
    q = "what is the owner's summer house address?"
    assert [f.ident for f in idx.hidden_named(q)] == ["root.summer_house_address"]
    assert "root.summer_house_address: Lindou 4" in _recall(q, profile_memory=pm)
    assert not idx.hidden_named("user summer house key") and not idx.hidden_named("what is the owner's summer house?")


# ══ R2-m3 — a description by its own ident ═══════════════════════════════════

def test_r2m3_a_description_opens_by_the_name_the_profile_prints(tmp_path):
    """World where it fails: the dotted ident opens an address field only: "relationships.markos_description",
    the name the profile block and the field catalogue print, finds nothing."""
    pm = _profile(tmp_path)
    for q in ("relationships.markos_description", "user relationships markos_description", "user markos_description"):
        assert f"relationships.markos_description: {DESCRIPTION}" in _recall(q, profile_memory=pm), q
    for q in ("relationships.markos", "relationships.markos_name", "markos_description of the task", "pet.dog_name"):
        assert DESCRIPTION not in _recall(q, profile_memory=pm), q


# ══ R2-M2 / R2-m1 — the conversation search's floor, and capitals ════════════

R2_TURNS = [("aaaaaaaa-1111-4111-8111-111111111111", "the laptop needs a new battery, IT said", "Order one."),
            ("bbbbbbbb-2222-4222-8222-222222222222", "tell us about the ferry to Kos", "It leaves at nine."),
            ("cccccccc-3333-4333-8333-333333333333", "the car is at the garage", "Fine."),
            ("dddddddd-4444-4444-8444-444444444444", "I bought a kayak for the summer", "Nice, is that ok?"),
            ("eeeeeeee-5555-4555-8555-555555555555", "we talked about it and it was fine", "OK then."),
            ("ffffffff-6666-4666-8666-666666666666", "the tax return is due in June", "Understood.")]


@pytest.mark.parametrize("query,sid", [
    ("my old laptop", "aaaaaaaa"), ("new kayak", "dddddddd"), ("ask about the garage", "cccccccc"),
    ("big kayak", "dddddddd"), ("what about my own kayak", "dddddddd"), ("try the garage", "cccccccc"),
    ("few ferry", "bbbbbbbb"), ("the laptop", "aaaaaaaa"), ("ferry Kos", "bbbbbbbb"), ("car garage", "cccccccc"),
    ("IT laptop", "aaaaaaaa"), ("tax", "ffffffff")])
def test_r2m2_a_short_word_beside_a_long_one_does_not_raise_the_floor(tmp_path, query, sid):
    """World where it fails: every term counts for the floor, so "my old laptop" needs "old" AND "laptop" in one
    window: the questions that found their conversation before short terms existed find nothing."""
    hits = _store(tmp_path, R2_TURNS).search_messages(query, 5)
    assert hits and hits[0]["session_id"].startswith(sid), (query, hits)


@pytest.mark.parametrize("query", [
    "laptop kayak", "garage ferry", "summer battery", "car tax", "dog tax", "kayak return", "new old big",
    "the car and the tax", "laptop for the garage", "vet"])
def test_r2m2_the_floor_itself_stands(tmp_path, query):
    """World where it fails: the floor is dropped with the fix: two long terms (or two short ones, with no long
    term) no longer have to sit together, and one shared word matches a conversation again (§4MJ)."""
    assert _store(tmp_path, R2_TURNS).search_messages(query, 5) == [], query


def test_r2m2_a_short_term_adds_to_the_score(tmp_path):
    """World where it fails: short terms are dropped beside a long one, so the line that also holds the short
    word no longer ranks first."""
    st = _store(tmp_path, [("11111111-1111-4111-8111-111111111111", "the garage called about the invoice", "Ok."),
                           ("22222222-2222-4222-8222-222222222222", "the car is at the garage", "Fine.")])
    hits = st.search_messages("car garage", 5)
    assert [h["session_id"][:8] for h in hits] == ["22222222", "11111111"] and hits[0]["score"] == 2


@pytest.mark.parametrize("query,sids", [
    ("IT", ["aaaaaaaa"]), ("US", []), ("OK", ["eeeeeeee"]), ("ok", []), ("it", []), ("AI", [])])
def test_r2m1_two_capitals_match_capitals_only(tmp_path, query, sids):
    """World where it fails: a two-letter term in capitals is matched on the lowered text, so "IT" finds every
    "it" and "US" every "us"."""
    hits = _store(tmp_path, R2_TURNS).search_messages(query, 5)
    assert sorted(h["session_id"][:8] for h in hits) == sids, (query, hits)


# ══ R2-M3 — the "PAST" note names visible values only ════════════════════════

def _past_world(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")                                   # replaces the placeholder "User"
    pm.update("root", "address", "Paros")
    pm.update("root", "address", ADDRESS)                                # a hidden field's earlier value
    pm.update("relationships", "husband_name", "Markos")
    pm.update("relationships", "markos_description", "bald")
    pm.update("relationships", "markos_description", DESCRIPTION)
    pm.update("relationships", "mother_description", "frail")
    assert "Removed" in pm.delete("relationships", "mother_description")  # a hidden field, removed
    pm.update("root", "company", "Kedros Shipping")
    pm.update("root", "company", "Orbitdata")                            # a visible field's earlier value
    pm.update("root", "gym", "Poseidon Fitness")
    assert "Removed" in pm.delete("root", "gym")                         # a visible field, removed
    pm.update("root", "drink", "tea")
    assert "Removed" in pm.delete("root", "drink")                       # a removed value under four characters
    return pm


@pytest.mark.parametrize("line", [
    "the front tyre is bald and needs changing", "we sailed to Paros in June", "the garden fence is frail",
    "create a postgres user for the reporting database", "the user asked about the ferry", "the tea is cold"])
def test_r2m3_no_past_note_from_a_hidden_field_the_placeholder_or_a_short_value(tmp_path, line):
    """World where it fails: every earlier value is a "past value": a line about a fence is marked with the
    mother's removed description (naming a hidden value), any line with "user" in it with `root.name "User"`,
    and a three-letter value marks every text that holds the word."""
    idx = RR.owner_index(_past_world(tmp_path))
    assert idx.past_values_in(line) == [] and idx.past_note(line) == "", line


def test_r2m3_the_past_note_still_names_a_visible_value(tmp_path):
    """World where it fails: the fix drops the note for the values it exists for (R4/R8)."""
    idx = RR.owner_index(_past_world(tmp_path))
    assert idx.past_values_in("I worked at Kedros Shipping then") == [("root.company", "Kedros Shipping")]
    assert 'root.gym "Poseidon Fitness"' in idx.past_note("I joined Poseidon Fitness this week")
    assert {i for i, _n, _v in idx._past} == {"root.company", "root.gym"}
    # the hidden earlier values are still HIDDEN (the gate, not the note)
    assert idx.hidden_hits("Markos is bald now") is not None


def test_r2m3_through_recall_and_the_diary(tmp_path):
    """World where it fails: one of the two surfaces builds its note from another list."""
    pm = _past_world(tmp_path)
    st = _store(tmp_path, [("11111111-1111-4111-8111-111111111111", "the garden fence is frail after the storm", "Fix it."),
                           ("22222222-2222-4222-8222-222222222222", "I work at Kedros Shipping now, a good job", "Noted.")])
    assert "since removed or replaced" not in _recall("garden fence", profile_memory=pm, session_store=st)
    assert 'root.company "Kedros Shipping"' in _recall("Kedros Shipping", profile_memory=pm, session_store=st)
    sm = _diary(tmp_path, [("how is the fence?", "The fence is frail."), ("where do I work?", "At Kedros Shipping.")])
    out = INT._render_recent(sm, 10, profile_memory=pm)
    assert "The fence is frail." in out and "mother_description" not in out
    assert 'root.company "Kedros Shipping"' in out


# ══ R2-M4 — the session title goes through the line's gate ═══════════════════

def _title_store(tmp_path):
    return _store(tmp_path, [
        ("11111111-1111-4111-8111-111111111111", f"send the invoice to my home address, {ADDRESS}",
         "I will send the invoice there."),
        ("22222222-2222-4222-8222-222222222222", "the invoice for the ferry to Kos is late", "I will chase the invoice.")])


def test_r2m4_a_title_that_holds_the_street_is_not_printed(tmp_path):
    """World where it fails: the gate reads the matched line only; the title (the first 60 characters of the
    conversation's FIRST message) is printed as it is, so the harmless reply "I will send the invoice there."
    comes back under "…my home address, Kaledonias 83"."""
    pm = _profile(_sub(tmp_path, "p"))
    out = _recall("invoice", profile_memory=pm, session_store=_title_store(tmp_path))
    assert "kaledonias" not in out.lower()
    assert "I will send the invoice there." in out and "title not shown" in out
    assert "the invoice for the ferry to Kos is late]" in out            # a harmless title is printed as before
    assert "were held back" not in out                                   # the line was shown: no row is "held back"


def test_r2m4_the_title_opens_with_the_address(tmp_path):
    """World where it fails: the title is withheld even from the query that asks for the address (visible →
    hidden), or shown without the on-request marker."""
    pm = _profile(_sub(tmp_path, "p"))
    out = _recall("user address", profile_memory=pm, session_store=SimpleNamespace(
        search_messages=lambda q, n, exclude_session_id="": [
            {"text": "I will send it there.", "role": "assistant", "title": f"my home address, {ADDRESS}",
             "session_id": "s-1", "updated_at": 0}]))
    line = next(ln for ln in out.splitlines() if "I will send it there." in ln)
    assert "Kaledonias 83" in line and "on request: never put it in a web search" in line


def test_r2m4_with_the_profile_unreadable_a_street_shaped_title_is_withheld(tmp_path):
    """World where it fails: with no profile to compare, the title is printed unchecked."""
    pm = _corrupt(_profile(_sub(tmp_path, "p")))
    out = _recall("invoice", profile_memory=pm, session_store=_title_store(tmp_path))
    assert "kaledonias" not in out.lower() and "I will send the invoice there." in out
    # one row was held back (the message with the street); the withheld TITLE of a line that is shown is none
    assert "so 1 stored row(s)" in out


# ══ R2-m2 — an unreadable profile: the diary shows the request only ══════════

def _answers_world(tmp_path):
    pm = _profile(_sub(tmp_path, "p"))
    sm = _diary(tmp_path, [("what does my mother look like?", "Danae is frail, walks with a cane, white curly hair."),
                           ("what is the ferry to Kos?", "The ferry leaves at nine.")])
    return pm, sm, SimpleNamespace(profile_memory=pm, memory_system=None)


def test_r2m2_unreadable_the_diary_shows_the_request_line_only(tmp_path):
    """World where it fails: with the profile unreadable only a street-shaped row is held back, and the diary
    prints "→ my answer: Danae is frail, walks with a cane…": a relative's description nothing can check."""
    pm, sm, ctx = _answers_world(tmp_path)
    for name, out in _views(sm, ctx).items():
        assert "→ my answer: The ferry leaves at nine." in out, name      # readable: the answers are there
    _corrupt(pm)
    views = dict(_views(sm, ctx))
    views["tool recent"] = str(asyncio.run(INT.tool_introspect(action="recent", self_model=sm, context=ctx)))
    views["tool recall"] = str(asyncio.run(INT.tool_introspect(action="recall", query="mother ferry",
                                                                self_model=sm, context=ctx)))
    for name, out in views.items():
        assert "my answer:" not in out and "walks with a cane" not in out and "leaves at nine" not in out, name
        assert "what is the ferry to Kos?" in out, name
        assert "my answers are left out" in out.lower(), name
    assert "what does my mother look like?" in views["recent"] and "what does my mother look like?" in views["tool recent"]


# ══ R2-m4 — a key with two spaces, a key with a hyphen ═══════════════════════

def test_r2m4_a_key_with_two_spaces_or_a_hyphen_is_judged(tmp_path):
    """World where it fails: the index names a field's mirror with ONE "_" per run of spaces and reads a
    predicate as word characters only; the graph writes one "_" per space and keeps a hyphen, so the edges of
    `blood  type` and `favourite-tea` were never judged (a replaced value stayed "current")."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "blood  type", "A+")
    pm.update("preferences", "favourite-tea", "sage")
    g = GraphMemory(tmp_path)
    g.sync_owner_field("blood  type", ["A+"], "root")
    g.sync_owner_field("favourite-tea", ["sage"], "preferences")
    import sqlite3
    with sqlite3.connect(g.db_path) as conn:
        preds = {r[0] for r in conn.execute("SELECT predicate FROM triplets WHERE lower(subject) = 'user'")}
    assert len(preds) == 2
    idx = RR.owner_index(pm)
    for pred in preds:                       # the predicates the graph REALLY wrote
        cur = "a+" if "BLOOD" in pred else "sage"
        assert not idx.edge_is_stale(f"(User) -[{pred}]-> ({cur})"), pred
        assert idx.edge_is_stale(f"(User) -[{pred}]-> (other)"), pred
        assert idx.edge_is_stale(f"(markos) -[IS_HUSBAND_OF]-> (User) -[{pred}]-> (other)"), pred
    assert idx.row_is_stale("User blood  type is B") and not idx.row_is_stale("User blood  type is A+")


# ══ R2-m5 — one gate per tool call, built off the event loop ═════════════════

def test_r2m5_one_index_per_introspect_call_built_in_a_thread(tmp_path, monkeypatch):
    """World where it fails: every diary section builds the owner index itself, on the event loop: twice or
    three times in one overview."""
    import threading
    pm = _profile(_sub(tmp_path, "p"))
    sm = _diary(tmp_path, [("book the ferry to Kos", "Booked."), ("what is the weather in Kos?", "Windy."),
                           ("what is my dog's name?", "Bruno."), ("where do I work?", "At Orbitdata."),
                           ("how is the tax return going?", "Filed.")])
    ctx = SimpleNamespace(profile_memory=pm, memory_system=None, self_model=sm)
    built = []
    real = RR.owner_index
    monkeypatch.setattr(RR, "owner_index", lambda p: (built.append(threading.get_ident()), real(p))[1])
    assert "earlier in that conversation" in INT._overview_selfhood(sm, ctx, public=False)
    assert len(built) >= 2                                            # the sections, each on its own: what a call must not do
    for action, kw in (("overview", {}), ("recent", {}), ("recall", {"query": "ferry"}), ("summary", {})):
        del built[:]

        async def _call():
            return threading.get_ident(), str(await INT.tool_introspect(action=action, self_model=sm, context=ctx, **kw))
        loop_thread, out = asyncio.run(_call())
        assert "ferry" in out, action
        assert len(built) == 1 and built[0] != loop_thread, (action, built)
        assert INT._GATE_MEMO.get() is None, action                   # nothing of one call reaches the next


def test_r2m5_the_gate_of_one_call_is_not_the_next_calls(tmp_path):
    """World where it fails: the gate built for one call outlives it (the same task goes on), and a value hidden
    since is shown by the next reader of the diary."""
    pm = ProfileMemory(_sub(tmp_path, "p"))
    pm.update("root", "name", "Elena")
    sm = _diary(tmp_path, [("where is the parcel?", f"It went to {ADDRESS}.")])
    ctx = SimpleNamespace(profile_memory=pm, memory_system=None, self_model=sm)

    async def _one_task():
        first = str(await INT.tool_introspect(action="recent", self_model=sm, context=ctx))
        pm.update("root", "address", ADDRESS)
        return first, INT._render_recent(sm, 10, profile_memory=pm), INT._GATE_MEMO.get()
    first, later, memo = asyncio.run(_one_task())
    assert "Kaledonias" in first and "Kaledonias" not in later and memo is None


def test_r2m5_the_gate_built_for_one_profile_serves_no_other(tmp_path):
    """World where it fails: a call that built its gate for NO profile (a public overview) hands that empty
    gate to a section that reads with the owner's profile: nothing is hidden."""
    pm = _profile(_sub(tmp_path, "p"))
    sm = _diary(tmp_path, [("where is the parcel?", f"It went to {ADDRESS}."), ("the ferry to Kos?", "At nine.")])
    out = asyncio.run(INT._with_owner_gate(None, lambda: INT._render_recent(sm, 10, profile_memory=pm)))
    assert "Kaledonias" not in out and "ferry" in out


# ══ R2-m6 — the gates two mutants removed without a test failing ═════════════

def test_r2m6_the_earlier_messages_of_a_talk_go_through_the_gate(tmp_path):
    """World where it fails: `_earlier_in_that_talk` lists the owner's earlier messages with no gate (or one that
    hides nothing): "send the parcel to Kaledonias 83…" is quoted in the overview."""
    pm = _profile(_sub(tmp_path, "p"))
    sm = _diary(tmp_path, [(f"send the parcel to {ADDRESS}", "Sent."), ("book the ferry to Kos", "Booked."),
                           ("what is the weather in Kos?", "Windy."), ("what is my dog's name?", "Bruno."),
                           ("how is the tax return going?", "Filed.")])
    ctx = SimpleNamespace(profile_memory=pm, memory_system=None)
    out = INT._overview_selfhood(sm, ctx, public=False)
    assert 'earlier in that conversation the owner said: "book the ferry to Kos"' in out
    assert "kaledonias" not in out.lower()
    # the same with a profile that cannot be read: a street-shaped message is not quoted
    _corrupt(pm)
    out = INT._overview_selfhood(sm, ctx, public=False)
    assert "kaledonias" not in out.lower() and "book the ferry to Kos" in out


class _MatterRows:
    """The part of a chroma collection `matters.open_matters` reads."""

    def __init__(self, rows):
        self.rows = rows

    def get(self, where=None, include=None):
        return {"documents": [t for t, _m in self.rows], "metadatas": [m for _t, m in self.rows]}

    def update(self, ids, metadatas):
        pass


def test_r2m6_what_is_going_on_goes_through_the_gate(tmp_path):
    """World where it fails: the overview's "going on in the owner's life" section is rendered with no gate
    (``hidden=None``): a matter stored before the address became on-request prints the street."""
    from ghost_agent.memory import matters as M
    now = time.time()
    rows = [(f"The owner's mother is moving in at {ADDRESS} next week.", "a", now - 3600),
            ("The owner's son Kosmas has his school play on Friday.", "b", now - 7200)]
    ms = SimpleNamespace(collection=_MatterRows([
        (t, {"type": "auto", "matter": M.matter_id(t), "matter_at": at}) for t, _name, at in rows]))
    pm = _profile(tmp_path)
    assert "Kaledonias" in M.render(ms, now)                           # the store holds it: the gate is what hides it
    out = INT._overview_matters(SimpleNamespace(memory_system=ms, profile_memory=pm))
    assert "school play" in out and "kaledonias" not in out.lower()


# ══ the scrubber with nothing to mask with: not sent unmasked ════════════════

def _restarted_over_a_corrupt_profile(tmp_path):
    pm = _corrupt(_profile(tmp_path))
    return ProfileMemory(tmp_path)           # a new process: no patterns from an earlier read


def test_r2_unmaskable_a_search_is_refused_not_sent_unmasked(tmp_path):
    """World where it fails: after a restart over a corrupt profile file the scrubber has no patterns and
    `scrub_tool_args` returns the call unchanged: "pizza near Kaledonias 83" goes out as written."""
    from ghost_agent.memory.egress import unmaskable_refusal
    from ghost_agent.tools.registry import _egress_scrubbed
    pm = _restarted_over_a_corrupt_profile(tmp_path)
    ctx = SimpleNamespace(profile_memory=pm, egress_profile=None)
    sent = []

    async def _search(**kw):
        sent.append(kw)
        return "results"
    out = asyncio.run(_egress_scrubbed("web_search", _search, ctx)(query="pizza near Kaledonias 83"))
    assert sent == [] and "could not be read" in str(out) and "nothing was sent" in str(out)
    assert getattr(out, "reason_code", None) == "profile_unreadable"
    for tool, args in (("browser", {"url": "https://example.org/?q=Kaledonias+83"}),
                       ("deep_research", {"query": "bakeries"}), ("fact_check", {"statement": "x"}),
                       ("system_utility", {"action": "weather", "location": "Kaledonias 83"}),
                       ("image_generation", {"prompt": "a harbour", "subjects": ["Kalopetres harbour"]}),
                       ("web_search", '{"query": "pizza"}')):
        assert unmaskable_refusal(tool, args, ctx) is not None, tool


def test_r2_unmaskable_refuses_nothing_else(tmp_path):
    """World where it fails: the refusal reaches a state it is not for, and ordinary web use stops: a profile
    that reads, a fresh install, a missing file, a profile that failed AFTER a good read (masked with the last
    good patterns), a tool whose text stays on the machine, a call with none of the outbound arguments."""
    from ghost_agent.memory.egress import scrub_tool_args, unmaskable_refusal
    q = {"query": "pizza near Kaledonias 83"}

    def _ctx(pm):
        return SimpleNamespace(profile_memory=pm, egress_profile=None)
    good = _profile(_sub(tmp_path, "good"))
    assert unmaskable_refusal("web_search", q, _ctx(good)) is None
    assert unmaskable_refusal("web_search", q, _ctx(ProfileMemory(_sub(tmp_path, "fresh")))) is None
    assert unmaskable_refusal("web_search", q, _ctx(None)) is None
    # read well once, then corrupt: the last good patterns mask it, nothing is refused
    args, changed = scrub_tool_args("web_search", q, _ctx(good))
    _corrupt(good)
    assert unmaskable_refusal("web_search", q, _ctx(good)) is None
    args, changed = scrub_tool_args("web_search", q, _ctx(good))
    assert changed and "Kaledonias" not in json.dumps(args)
    # the file is GONE, from a store known to have held a profile (write-protected, "degraded"): nothing to wait
    # for, not refused
    from ghost_agent.memory import store_watch
    gone = _profile(_sub(tmp_path, "gone"))
    store_watch.note(Path(gone.file_path).parent, {"profile": 40})
    Path(gone.file_path).unlink()
    lost = ProfileMemory(tmp_path / "gone")
    lost.load()
    assert lost._degraded is True
    assert unmaskable_refusal("web_search", q, _ctx(lost)) is None
    # unreadable, no patterns: only the calls whose free text leaves
    bad = _restarted_over_a_corrupt_profile(_sub(tmp_path, "bad"))
    assert unmaskable_refusal("web_search", q, _ctx(bad)) is not None
    for tool, args in (("execute", {"code": "import requests; requests.get('https://example.org')"}),
                       ("file_system", {"operation": "download", "url": "https://example.org/a.pdf"}),
                       ("knowledge_base", {"action": "ingest", "url": "https://example.org/a.pdf"}),
                       ("system_utility", {"action": "check_health"}),
                       ("image_generation", {"prompt": "a harbour at dusk"}),
                       ("recall", {"query": "my address"}), ("web_search", {})):
        assert unmaskable_refusal(tool, args, _ctx(bad)) is None, tool
    # the file is repaired: the next call goes out (and is masked)
    Path(bad.file_path).write_text(json.dumps({"root": {"name": "Elena", "address": ADDRESS}}), encoding="utf-8")
    assert unmaskable_refusal("web_search", q, _ctx(bad)) is None
    args, changed = scrub_tool_args("web_search", q, _ctx(bad))
    assert changed and "Kaledonias" not in json.dumps(args)
