"""§4WL — the owner's home area reaches the tools that need a place (2026-12-06).

Live, ten owner requests in five minutes: the profile held the town ("Athens,
Greece") AND the street address; the weather and the location check used the
town only (the model even passed `location="Athens"` itself, copied from the
profile it is shown), so the forecast was the city centre's, 3 °C off the
owner's suburb; the model then told the owner twice that no address is on
file; a re-save of the recalled address was refused by the outside-content
wall and the right answer went out as a failed turn; and the address was
finally written a second time under `root.home_address`.

What changed: the SUBURB of the home address is what the weather and the
location check use — in the tools only, never in the prompt — read out of the
address by an accept-only rule and confirmed by the geocoder near the town;
the location check and the profile note say the address is on file; a value
the profile already holds is answered before the wall; and the same address
is not stored under a second key.

Review r1 (two readers) is in here too: the first cut kept "whatever was not
stripped" of an address and sent "83 Kaledonias St", "Apt 4" and a phone
number to the geocoder; it matched the suburb's country by word (Crete for
Attica); it called a town forecast the home area's; and it MOVED a home
address into the stored field, which replaced the address with "House 12
with a garden".

Each test names, or is named after, the world where it fails. All owner data
here is fictional.
"""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, unquote, urlparse

import pytest

from ghost_agent.memory.egress import home_area_parts
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.tools import system as SYS
from ghost_agent.tools.outcome import OutcomeStatus
from ghost_agent.utils import provenance as P
from ghost_agent.utils.logging import request_id_context

STREET = "Kaledonias 83, Kalopetres, Athens, Greece"
STREET_PC = "Kaledonias 83 Kalopetres 10101, Athens, Greece"
TOWN = "Athens, Greece"
HOME = "Kalopetres, Athens, Greece"
#: what must never be asked of a geocoder, printed in a result or logged
PRIVATE = ("kaledonias", "καλεδον", "83", "10101", "101 01", "markos", "markou", "papadopoulos", "apt", "flat",
           "floor", "orofos", "building", "bell", "1234567", "sw1a", "1010", "eighty", "megalis", "agiou", "agias")


def _profile(**root):
    return {"root": dict(root)}


def _clean(text):
    low = str(text).lower()
    return not any(p in low for p in PRIVATE)


# ── the places an address names: accept-only ─────────────────────────────────

@pytest.mark.parametrize("address,want", [
    ("Kaledonias 83, Kalopetres, Athens, Greece", ["Kalopetres", "Athens", "Greece"]),
    ("Kaledonias 83 Kalopetres 10101, Athens, Greece", ["Kalopetres", "Athens", "Greece"]),
    ("Kaledonias 83, Kalopetres", ["Kalopetres"]),
    ("Kaledonias 83, Kalopetres 10101", ["Kalopetres"]),
    ("Kaledonias 83, 10101 Kalopetres", ["Kalopetres"]),
    ("Kaledonias 83A, Kalopetres", ["Kalopetres"]),
    ("Kaledonias 83-85, Kalopetres 10101", ["Kalopetres"]),
    ("Kaledonias and Markou 83, Kalopetres 10101", ["Kalopetres"]),          # all before the number is the street
    ("Agias Kaledonias tis Megalis 83, Kalopetres 10101", ["Kalopetres"]),
    ("83 Kaledonias St, Kalopetres 10101, Athens", ["Kalopetres", "Athens"]),  # number first: the part is the street
    ("1 Kaledonias, Kalopetres 10101", ["Kalopetres"]),
    ("Καλεδονίας 83 Καλοπέτρες 101 01 Αθήνα", ["Καλοπέτρες", "Αθήνα"]),        # the Greek postcode splits two places
    ("Kaledonias 83, Nea Kalopetres, Athens", ["Nea Kalopetres", "Athens"]),
    ("Kaledonias 83, Stratford upon Avon Parva", ["Stratford upon Avon Parva"]),  # four words: still a place
])
def test_the_places_an_address_names(address, want):
    assert home_area_parts(address) == want


@pytest.mark.parametrize("address", [
    "", None, 83, ["Kaledonias 83, Kalopetres"],
    "Kaledonias 83",                                             # no place in it → handled by the caller, see below
    "Kalopetres",                                                # no street: not an address this reads
    "83, Kaledonias, Kalopetres 10101", "Kaledonias, 83, Kalopetres 10101",
    "Kalopetres, Kaledonias 83, 10101 Athens", "Kalopetres 10101, Kaledonias 83", "10101 Kalopetres, Kaledonias 83",
    "Apt 4, Kaledonias 83, Kalopetres 10101", "Flat 4, 83 Kaledonias Street, Kalopetres 10101",
    "c/o Markos, Kaledonias 83, Kalopetres 10101", "Building B, Kaledonias 83, Kalopetres 10101",
    "Kaledonias83, Kalopetres 10101", "Kaledonias 12345, Kalopetres", "Kaledonias eighty-three, Kalopetres 10101",
    "Kaledonias 83, Apt 4, Kalopetres 10101, Athens", "Kaledonias 83, 2nd floor, Kalopetres 10101",
    "Kaledonias 83, 3os orofos, Kalopetres", "Kaledonias 83 3rd floor Kalopetres 10101",
    "Kaledonias 83, Kalopetres 10101 (ring bell Papadopoulos)",
    "Kaledonias 83, Kalopetres 10101, Athens, Greece, +30 210 1234567",
    "Kaledonias 83, Kalopetres, SW1A 1AA, London", "Kaledonias 83, Kalopetres, 1010, Wien",
    "Kaledonias 83, Kalopetres, 101010", "Kaledonias 83, Kalopetres, 1010 1",
    "Kaledonias 83, Building B, Kalopetres", "Kaledonias 83, Rear Entrance, Kalopetres",
    "Kaledonias 83, Top Floor, Kalopetres", "Kaledonias 83, Kalopetres, Odos Markou",
    "Kaledonias 83, one two three four five",                    # five words: not a place name
    "Kaledonias 83, Kalopetres; Athens", "Kaledonias 83, Kalopetres / Athens",
    # review r2: the first part is a unit, a number word or a box — the street is elsewhere
    "Flat 4, Kaledonias Court, Kalopetres", "Apt 4, Kaledonias, Kalopetres", "Floor 3, Kaledonias Tower, Athens",
    "Unit 4, Kaledonias Mews, Kalopetres 10101", "House 12, Kaledonias, Kalopetres", "Villa 7, Kaledonias, Kalopetres",
    "No 83, Kaledonias, Kalopetres", "Nr 83, Kaledonias, Kalopetres", "Number 83, Kaledonias, Kalopetres",
    "Οδός 83, Καλεδονίας, Καλοπέτρες", "Box 83, Markos Papadopoulos, Kalopetres",
    "Athens 1010, Kaledonias", "1010 Wien, Kaledoniasgasse",                # a 4-digit number is no house number
    "Kaledonias 83, TK 10101, Kalopetres", "Kaledonias 83 bis, Kalopetres", "Kaledonias 83 b Kalopetres",
    "Kaledonias 83, GR 10101 Athens", "Kaledonias 83, basement, Kalopetres", "Kaledonias 83, corner Markou",
    "Kaledonias 83, Kalopetres\nAthens", "Kaledonias 83\tElena\tKalopetres", "Kaledonias 83, Kalopetres\x07",
    "Kaledonias  83, Kalopetres", "Kaledonias 83, Nea  Kalopetres",
    "Kaledonias 83, Kalopetres \u1379\u136b",                               # numerals that are not decimal digits
    "Kaledonias 83, Kalopetres 210 12 34567", "Kaledonias 83, Kalopetres, 69012 34567 Markos",   # r3: a phone
    "Kaledonias 83, Kalopetres 10101Athens", "Kaledonias 83, Kalopetres\u2028Athens",
])
def test_an_address_in_any_other_shape_names_no_place(address):
    """Fails where the rule keeps what it did not strip (review r1): each of
    these gave a street, a unit, a name, a phone or a postcode to the geocoder."""
    assert home_area_parts(address) == []


def test_the_text_is_normalised_before_it_is_read():
    assert home_area_parts("Kaledonias 83\uff0cKalopetres") == ["Kalopetres"]          # a full-width comma
    assert home_area_parts("Kaledonias 83, Kalo\u200bpetres") == ["Kalopetres"]       # a zero-width space
    assert home_area_parts("Kaledonias\u00a083, Kalopetres") == ["Kalopetres"]        # a no-break space
    assert home_area_parts("Kaledonias 83, Kalopetres AB10101") == []                 # not a postcode: inside a word

    class Addr:                                                                       # only text is an address
        def __str__(self):
            return "Kaledonias 83, Kalopetres"
    assert home_area_parts(Addr()) == []
    assert home_area_parts("Odos Kaledonias 83, Kalopetres") == ["Kalopetres"]        # a street word in the street


@pytest.mark.parametrize("address", [
    "Kaledonias 83, Flat-C, Kalopetres 10101, Athens", "Kaledonias 83 Apt.C, Kalopetres 10101",
    "Kaledonias 83, Kaledonias-Court, Kalopetres", "Kaledonias 83, c.o. Markos, Kalopetres",
    "Kaledonias 83, Tel.-Markos, Kalopetres", "Kaledonias 83, Block-B, Kalopetres", "Kaledonias 83, O'Markos, Kalopetres",
    "Kaledonias 83, Apt., Kalopetres", "Apt. 4, Kaledonias, Kalopetres", "No. 83, Kaledonias, Kalopetres",
    "c/o 83, Kaledonias, Kalopetres", "Kaledonias 83, .Kalopetres", "Kaledonias 83, -",
])
def test_punctuation_joins_nothing_into_a_word(address):
    """Review r4: with . ' - allowed inside a word, "Flat-C" and "c.o. Markos"
    were words no list knew. A word is letters."""
    assert home_area_parts(address) == []
    for key in ("address", "residence"):
        data = {"root": {"location": TOWN, key: address}}
        assert SYS._home_suburb(data) is None and SYS._find_location_in_profile(data) == TOWN


@pytest.mark.parametrize("address", ["Flat-C 83, Kaledonias, Kalopetres", "Apt.C 83, Kaledonias, Kalopetres",
                                     "Bldg-B 83, Markos, Kalopetres", "O'Flat 83, Kaledonias, Kalopetres"])
def test_punctuation_makes_no_street_either(address):
    """Review r5: the street position — "Flat-C 83" as one street word, and the real street read as the suburb."""
    assert home_area_parts(address) == []
    assert SYS._find_location_in_profile(_profile(location=TOWN, address=address)) == TOWN


@pytest.mark.parametrize("value", ["Flat-C, Kaledonias-Court, Kalopetres", "Apt.C, Athens", "c.o. Markos, Athens",
                                   "P.O.Box, Athens", "Odos-Kaledonias, Athens", "Flat C, Kaledonias Court, Kalopetres"])
def test_a_hidden_field_without_a_digit_is_read_strictly(value):
    for key in ("residence", "home"):
        assert SYS._find_location_in_profile({"root": {key: value}}) is None
    assert SYS._find_location_in_profile({"work": {"address": value}}) is None


@pytest.mark.parametrize("town", [
    "Tel Aviv", "Denver, CO", "Athens, GR", "Oslo, NO", "Mobile, Alabama", "Villa María, Argentina", "A Coruña",
    "Co. Cork", "Bury St Edmunds", "Frankfurt (Oder)", "Hall in Tirol, Austria", "Road Town, Tortola", "St. Louis, USA",
    "Stoke-on-Trent, UK", "Washington, D.C.", "Las Palmas de Gran Canaria", "Box Hill, Australia", "The Hague",
])
def test_the_town_is_read_as_it_always_was(town):
    """Review r4: the strict rule, applied to the town, lost 247 real towns
    of 904 tried. The town is not a hidden field; it is the place as written."""
    assert SYS._profile_town(_profile(location=town)) == town
    assert SYS._find_location_in_profile(_profile(location=town)) == town
    assert SYS._weather_place(None, _profile(location=town)) == (town, None, "")
    data = _profile(location=town, address="Kaledonias 83, Kalopetres")
    assert SYS._weather_place(None, data) == (town, "Kalopetres", "")


@pytest.mark.parametrize("town,hint", [
    ("Athens, Greece", "central Athens"), ("New York, USA", "central New York"), ("The Hague", "central The Hague"),
    ("Isle of Wight", "central Isle of Wight"), ("Tel Aviv", "central Tel Aviv"),
    ("Central Coast, Australia", ""), ("Downtown Dubai, UAE", ""),          # no phrase asks for these towns' centre
])
def test_the_hint_is_a_phrase_that_works(town, hint):
    data = _profile(location=town, address="Kaledonias 83, Kalopetres")
    assert SYS._centre_hint(data) == hint
    if hint:
        assert SYS._weather_place(hint, data) == (town, None, hint)
    assert SYS._centre_hint({}) == "" and SYS._centre_hint(None) == ""
    line = SYS._home_note("REPORT x", "Kalopetres", "suburb", town.split(",")[0], hint).splitlines()[1]
    assert line.endswith(f"ask for '{hint}'." if hint else "read as where they live.") and "''" not in line


def test_a_town_named_of_has_no_centre_phrase():
    data = _profile(location="Of, Turkey", address="Kaledonias 83, Kalopetres")
    for asked in ("central", "the centre", "the centre of"):
        assert SYS._weather_place(asked, data) == (asked, None, asked)


@pytest.mark.parametrize("shape", ["dict", "int", "bool", "text", "text coordinates"])
def test_a_town_answer_without_usable_coordinates_is_said_once(shape):
    rows = {"dict": {"0": GR_TOWN}, "int": 7, "bool": True, "text": "Athens",
            "text coordinates": [dict(GR_TOWN, latitude="37.98")]}[shape]
    town = lambda n: _Resp(200, {"results": rows})
    out, seen, _ = _weather({"Athens, Greece": town})
    assert _asked(seen) == ["Athens, Greece"]                  # one request, no retry on a broken answer
    assert "no usable coordinates" in out and "Underlying: None" not in out


@pytest.mark.parametrize("suburb", ["Kentro", "Downtown", "Central Park"])
def test_a_suburb_named_like_a_centre_is_still_the_suburb(suburb):
    data = _profile(location=TOWN, address=f"Kaledonias 83, {suburb} 10101, Athens")
    assert SYS._home_suburb(data) == suburb
    for asked in (suburb, f"{suburb}, Athens", f"{suburb}, Athens, Greece"):
        assert SYS._weather_place(asked, data) == (TOWN, suburb, asked)


def test_the_centre_branch_is_an_exact_phrase_too():
    for asked in ("central", "central Greece", "downtown Kalopetres", "Athens central station"):
        assert SYS._weather_place(asked, BOTH) == (asked, None, asked)


def test_the_towns_coordinates_are_numbers_or_the_town_is_not_resolved():
    bad = dict(GR_TOWN, latitude="37.98&hourly=x")
    out, seen, _ = _weather({"Athens, Greece": [bad], "Kalopetres": [GR_SUBURB]})
    assert not _forecasts(seen) and out.startswith("SYSTEM ERROR")
    assert SYS._nearest_match([dict(GR_SUBURB, longitude=200.0), GR_SUBURB], None) is GR_SUBURB
    assert SYS._nearest_match([dict(GR_SUBURB, longitude=-180.0)], None) is not None


def test_the_home_address_field_is_not_also_the_town():
    """`root.home` holds the address: it is read for its suburb, and the town
    comes from the rest of it — not "Kalopetres, Athens" asked whole."""
    data = {"root": {"home": "Kaledonias 83, Kalopetres, Athens"}}
    assert SYS._profile_town(data) is None
    assert SYS._weather_place(None, data) == ("Athens", "Kalopetres", "")
    assert SYS._profile_town({" Relationships ": {"home": "Lisbon"}}) is None


def test_every_word_of_the_list_is_no_place():
    from ghost_agent.memory import egress as E
    assert len(E._HA_NOT_A_PLACE) > 50
    for w in sorted(E._HA_NOT_A_PLACE):
        if w != "st":                                   # a leading "St" is Saint
            assert home_area_parts(f"Kaledonias 83, {w.title()} Kalopetres") == [], w
        assert home_area_parts(f"Kaledonias 83, Nea {w.title()}") == [], w
        assert home_area_parts(f"Kaledonias 83, Kalopetres, {w}") == [], w


# every shape the first review sent out, used again end to end further down
LEAKY_SHAPES = [
    "83 Kaledonias St, Kalopetres 10101, Athens", "83 Kaledonias Street, Kalopetres, 10101",
    "83, Kaledonias, Kalopetres 10101", "Kaledonias, 83, Kalopetres 10101", "Kalopetres, Kaledonias 83, 10101 Athens",
    "Kalopetres 10101, Kaledonias 83", "10101 Kalopetres, Kaledonias 83", "Apt 4, Kaledonias 83, Kalopetres 10101",
    "Flat 4, 83 Kaledonias Street, Kalopetres 10101", "c/o Markos, Kaledonias 83, Kalopetres 10101",
    "Building B, Kaledonias 83, Kalopetres 10101", "Kaledonias83, Kalopetres 10101", "1 Kaledonias, Kalopetres 10101",
    "Kaledonias 12345, Kalopetres", "Kaledonias eighty-three, Kalopetres 10101",
    "Kaledonias and Markou 83, Kalopetres 10101", "Agias Kaledonias tis Megalis 83, Kalopetres 10101",
    "Agiou Ioanni Kaledonias 83, Kalopetres 10101", "Kaledonias 83-85, Kalopetres 10101",
    "Kaledonias 83, Apt 4, Kalopetres 10101, Athens", "Kaledonias 83, 2nd floor, Kalopetres 10101",
    "Kaledonias 83, 3os orofos, Kalopetres", "Kaledonias 83 3rd floor Kalopetres 10101",
    "Kaledonias 83, Kalopetres 10101 (ring bell Papadopoulos)",
    "Kaledonias 83, Kalopetres 10101, Athens, Greece, +30 210 1234567", "Kaledonias 83, Kalopetres, SW1A 1AA, London",
    "Kaledonias 83, Kalopetres, 1010, Wien", "Kaledonias 83, Kalopetres, 101010", "Kaledonias 83, Kalopetres, 1010 1",
    "Καλεδονίας 83 Καλοπέτρες 101 01 Αθήνα", "Kaledonias 83 Kalopetres 10101 Athens Greece",
    STREET, STREET_PC, "Kaledonias 83",
    "Flat 4, Kaledonias Court, Kalopetres", "Apt 4, Kaledonias, Kalopetres", "No 83, Kaledonias, Kalopetres",
    "Athens 1010, Kaledonias", "Box 83, Markos Papadopoulos, Kalopetres", "Kaledonias 83, Kalopetres\nMarkos",
]
LEAKY_TOWNS = [TOWN, "83 Kaledonias St, Athens", "Athens, Kaledonias 83", "Kaledonias 83, Athens", None,
               "c/o Markos, Kaledonias 83, Athens", "Flat 4, Kaledonias Court, Athens"]


@pytest.mark.parametrize("address", LEAKY_SHAPES)
@pytest.mark.parametrize("town", LEAKY_TOWNS)
def test_no_part_of_the_street_is_in_the_place_the_tools_use(address, town):
    for key in ("address", "home", "residence"):          # r2: the same shapes under the other home keys
        _no_street_in({"root": {k: v for k, v in (("location", town), (key, address)) if v}}, address, town)


def _no_street_in(data, address, town):
    for got in (SYS._home_suburb(data), SYS._home_area(data), SYS._profile_town(data),
                SYS._find_location_in_profile(data), *SYS._weather_place(None, data)[:2],
                *SYS._weather_place("Athens", data)[:2]):
        assert got is None or _clean(got), (got, address, town)


# ── the home address in a profile ────────────────────────────────────────────

@pytest.mark.parametrize("data,want", [
    ({"root": {"location": TOWN, "address": STREET}}, ("root", "address", STREET)),
    ({"root": {"home_address": STREET}}, ("root", "home_address", STREET)),
    ({"personal": {"residence": STREET_PC}}, ("personal", "residence", STREET_PC)),
    # `address` before another key name, whatever the stored order …
    ({"root": {"home_address": "Old 1, Elsewhere", "address": STREET}}, ("root", "address", STREET)),
    # … and before `root`: the key decides first, the category second
    ({"root": {"home_address": "Old 1, Elsewhere"}, "personal": {"address": STREET}}, ("personal", "address", STREET)),
    ({"personal": {"address": "Old 1, Elsewhere"}, "root": {"address": STREET}}, ("root", "address", STREET)),
    # the stamped (raw) shape, and a list: the value stored last that is an address
    ({"root": {"address": {"v": STREET, "as_of": "2026-07-07"}}}, ("root", "address", STREET)),
    ({"root": {"address": ["Old 1, Elsewhere", STREET]}}, ("root", "address", STREET)),
    ({"root": {"address": [STREET, "Athens"]}}, ("root", "address", STREET)),
    ({"root": {"lives_at": STREET}}, ("root", "lives_at", STREET)),
    ({"root": {"domicile": STREET}}, ("root", "domicile", STREET)),
    ({"Root": {"Address": STREET}}, ("Root", "Address", STREET)),            # the stored names, as written
])
def test_the_home_address_is_found(data, want):
    assert ProfileMemory.home_address_in(data) == want


@pytest.mark.parametrize("data", [
    {}, None,
    {"root": {"location": TOWN}},
    {"root": {"address": "Athens, Greece"}},                       # a town under the key: no street
    {"root": {"email_address": "owner 12 example"}},               # another kind of address
    {"root": {"work_address": STREET}}, {"root": {"billing_address": STREET}},
    {"root": {"mailing_address": STREET}}, {"root": {"postal_address": STREET}},
    {"root": {"postcode": "10101"}},                               # a part of one
    {"work": {"address": STREET}}, {"relationships": {"address": STREET}},   # not an owner category
    {"root": {"address": ""}}, {"root": {"address": None}}, {"root": {"address": 83}}, {"root": {"address": []}},
])
def test_what_is_not_a_home_address(data):
    assert ProfileMemory.home_address_in(data) is None


@pytest.mark.parametrize("key", ["address", "home_address", "homeaddress", "street_address", "streetaddress",
                                 "residential_address", "home_addr", "homeaddr", "addr", "home", "house",
                                 "residence", "domicile", "lives_at", "livesat"])
def test_every_home_address_key_is_hidden_from_the_prompt(key, tmp_path):
    """A key the home-address rule accepts and the prompt rule does not hide
    would put the address into every prompt (review r1: `houseaddr`)."""
    assert ProfileMemory._HOME_ADDRESS_KEY.search(key)
    assert ProfileMemory(tmp_path).is_on_demand("root", key) is True


def test_a_hand_written_key_with_padding_is_hidden_too(tmp_path):
    assert ProfileMemory(tmp_path).is_on_demand("root", "home ") is True


@pytest.mark.parametrize("key", ["address_line_1", "address2", "addresses", "houseaddr", "fulladdr", "mailing_address", "postal_address", "current_address",
                                 "work_address", "email_address", "postcode", "street", "home_town", "location"])
def test_keys_that_are_not_the_home_address(key):
    assert not ProfileMemory._HOME_ADDRESS_KEY.search(key)


# ── the suburb, the home area, the location the tools use ────────────────────

@pytest.mark.parametrize("data,suburb,area", [
    (_profile(location=TOWN, address=STREET), "Kalopetres", HOME),
    (_profile(location=TOWN, address=STREET_PC), "Kalopetres", HOME),
    (_profile(location=TOWN, address="Kaledonias 83, Kalopetres"), "Kalopetres", HOME),
    # no town in the profile: the places the address itself names
    (_profile(address=STREET), "Kalopetres", HOME),
    (_profile(address="Kaledonias 83, Kalopetres"), "Kalopetres", "Kalopetres"),
    # a town the address contradicts is not mixed into one label (review r1)
    (_profile(location="Thessaloniki, Greece", address=STREET), "Kalopetres", "Kalopetres, Thessaloniki, Greece"),
    # the address names the town only: there is no suburb, whatever the case
    (_profile(location=TOWN, address="Kaledonias 83, Athens, Greece"), None, None),
    (_profile(location="athens, GREECE", address="Kaledonias 83, Athens"), None, None),
    (_profile(location=TOWN, address="Kaledonias 83"), None, None),
    (_profile(location=TOWN, address="Kaledonias 83, Apt 4, Kalopetres"), None, None),   # not read with certainty
    (_profile(location=TOWN), None, None),
    # the town again, in the address's own spelling, is no suburb (review r2)
    (_profile(location=TOWN, address="Kaledonias 83, 10101 Athens Greece"), None, None),
    (_profile(location=TOWN, address="Kaledonias 83, Greece"), None, None),
    (_profile(location="Athens", address="Kaledonias 83, Athens Greece"), None, None),
    ({}, None, None), (None, None, None),
])
def test_the_suburb_and_the_home_area(data, suburb, area):
    assert SYS._home_suburb(data) == suburb
    assert SYS._home_area(data) == area


@pytest.mark.parametrize("data,want", [
    (_profile(location=TOWN, address=STREET), HOME),                              # the area before the town
    (_profile(location=TOWN, address="Kaledonias 83"), TOWN),                     # no place in the address
    (_profile(location=TOWN, address="Kaledonias 83, Apt 4, Kalopetres"), TOWN),  # unread address: the town, as before
    (_profile(location=TOWN), TOWN),
    (_profile(address=STREET_PC), HOME),
    (_profile(location=["Sparta, Greece", TOWN]), TOWN),                          # a list: its last value, not its repr
    (_profile(location="83 Kaledonias St, Athens"), "Athens"),
    (_profile(location="Athens, Kaledonias 83"), None),                           # not a shape that is read: nothing
    (_profile(location="London SW1A 1AA", city="London"), "London"),              # … and the next value is tried
    ({"root": {"location": "10101"}, "personal": {"location": "Athens"}}, "Athens"),
    ({"root": {"home": "c/o Markos Papadopoulos, Kaledonias 83, Kalopetres 10101"}}, None),
    ({"personal": {"home": "Markos Papadopoulos, Kaledonias 83, Athens"}}, None),
    ({"root": {"residence": "Kaledonias 83, Kalopetres 10101"}}, "Kalopetres"),
    (_profile(location="c/o Markos, Kaledonias 83, Athens"), None),
    ({"relationships": {"address": "Markou 2, Kalopetres"}}, None),               # somebody else's address
    ({"relationships": {"elena_address": "Markou 2, Kalopetres"}}, None),
    ({"root": {"email_address": "Box 5, markos, example"}}, None),
    ({"work": {"address": "Suite 4, Orbit Plaza, Marousi"}}, None),
    ({"work": {"address": "Flat 4, Orbit 5, Marousi"}}, None),                    # unread: nothing, not "what is left"
    ({"work": {"elena_address": "Markou 2, Kalopetres"}}, None),                  # "address" in the key is not enough
    ({"root": {"email_address": "Markou 5, Kalopetres"}}, None),
    ({"work": {"office_address": "Orbit 5, Marousi"}}, "Marousi"),
    ({"root": "junk", "personal": ["x"]}, None),
    # r3: a digit-free value is read strictly too
    ({"root": {"residence": "Flat C, Kaledonias Court, Kalopetres"}}, None),
    ({"personal": {"home": "Kaledonias Street, top floor, bell Markos, Kalopetres"}}, None),
    ({"root": {"home": "Kalopetres, Athens"}}, "Kalopetres, Athens"),
    (_profile(location="St. Louis, USA"), "St. Louis, USA"),                      # Saint, not Street
    (_profile(location="São Paulo"), "São Paulo"),
    ({"relationships": {"home": "Lisbon"}}, None),                                # somebody else's home
    ({"root": {"address": "Kalopetres, Athens"}}, "Kalopetres, Athens"),          # no street in it: a place
    ({"root": {"billing_address": STREET}}, "Kalopetres, Athens, Greece"),
    ({"work": {"address": ["Orbit 5, Marousi, Greece"]}}, "Marousi, Greece"),     # a list
    ({"root": {"home": STREET}}, HOME),                                           # the address under `home`: its suburb
    (_profile(city="Athens"), "Athens"),
    ({"personal": {"location": TOWN}}, TOWN),
    ({"work": {"address": "Orbit 5, Marousi, Greece"}}, "Marousi, Greece"),       # an address-only profile keeps its place
    ({}, None),
])
def test_the_location_the_tools_use(data, want):
    assert SYS._find_location_in_profile(data) == want


# ── which place a weather call means ─────────────────────────────────────────

BOTH = _profile(location=TOWN, address=STREET)


@pytest.mark.parametrize("asked,want", [
    (None, (TOWN, "Kalopetres", "")),
    ("", (TOWN, "Kalopetres", "")),
    ("   ", (TOWN, "Kalopetres", "")),
    ("Athens", (TOWN, "Kalopetres", "Athens")),                 # the town the model copies from the profile
    ("athens", (TOWN, "Kalopetres", "athens")),
    ("Athens, Greece", (TOWN, "Kalopetres", "Athens, Greece")),
    ("Athens ,Greece", (TOWN, "Kalopetres", "Athens ,Greece")),
    ("Athens Greece", (TOWN, "Kalopetres", "Athens Greece")),
    ("Athens.", (TOWN, "Kalopetres", "Athens.")),
    # the location check's own answer, fed back (review r1: it was asked whole and not found)
    ("Kalopetres, Athens, Greece", (TOWN, "Kalopetres", "Kalopetres, Athens, Greece")),
    ("Kalopetres, Athens", (TOWN, "Kalopetres", "Kalopetres, Athens")),
    ("Kalopetres", (TOWN, "Kalopetres", "Kalopetres")),
    # the town itself
    ("Athens centre", (TOWN, None, "Athens centre")),
    ("central Athens", (TOWN, None, "central Athens")),
    ("Athens city centre", ("Athens city centre", None, "Athens city centre")),   # r3: only the exact phrase
    ("Athens Kalopetres", ("Athens Kalopetres", None, "Athens Kalopetres")),      # r3: the order is part of a name
    ("Greece, Athens", ("Greece, Athens", None, "Greece, Athens")),
    ("Kalopetres Greece", ("Kalopetres Greece", None, "Kalopetres Greece")),
    ("downtown Athens, Greece", (TOWN, None, "downtown Athens, Greece")),
    ("the centre of Athens", (TOWN, None, "the centre of Athens")),
    # anything else: as given
    ("Greece", ("Greece", None, "Greece")),                     # the country alone is not "where I live"
    ("Athens, Georgia", ("Athens, Georgia", None, "Athens, Georgia")),
    ("Athens, Attica, Greece", ("Athens, Attica, Greece", None, "Athens, Attica, Greece")),
    ("Paris", ("Paris", None, "Paris")),
    ("Nea Kalopetres", ("Nea Kalopetres", None, "Nea Kalopetres")),
    # centre words in OTHER places are part of their names (review r1)
    ("Mexico City centre", ("Mexico City centre", None, "Mexico City centre")),
    ("Central African Republic", ("Central African Republic", None, "Central African Republic")),
    ("Cape Town", ("Cape Town", None, "Cape Town")),
    ("Downtown Dubai", ("Downtown Dubai", None, "Downtown Dubai")),
    ("Athens Central Park, New York", ("Athens Central Park, New York", None, "Athens Central Park, New York")),
    ("kentro Athens", (TOWN, None, "kentro Athens")),
    ("Kalopetres centre", ("Kalopetres centre", None, "Kalopetres centre")),     # the suburb has no "centre" reading
    ("city centre", ("city centre", None, "city centre")),                       # no town named: not ours
    ("Kalo", ("Kalo", None, "Kalo")), ("Athens airport", ("Athens airport", None, "Athens airport")),
    ("New Athens", ("New Athens", None, "New Athens")),
    ("Athens 10101", ("Athens 10101", None, "Athens 10101")),                    # a number: as given
    (0, (TOWN, "Kalopetres", "")), (["Athens"], (TOWN, "Kalopetres", "")),      # no place name at all
])
def test_the_place_a_weather_call_means(asked, want):
    assert SYS._weather_place(asked, BOTH) == want


@pytest.mark.parametrize("data,asked,want", [
    (_profile(location=TOWN), None, (TOWN, None, "")),              # no address: the town, as before
    (_profile(location=TOWN), "Athens", ("Athens", None, "Athens")),
    (_profile(location=TOWN), "Athens centre", ("Athens centre", None, "Athens centre")),   # no home area: as given
    # r3: a centre word does not turn a longer name into the owner's town
    (_profile(location="Kansas, USA"), "Kansas City downtown", ("Kansas City downtown", None, "Kansas City downtown")),
    (_profile(location="Mexico"), "Mexico City centre", ("Mexico City centre", None, "Mexico City centre")),
    (_profile(location="Quebec, Canada"), "downtown Quebec City", ("downtown Quebec City", None, "downtown Quebec City")),
    # r3: a place made of the town's and the suburb's words is another place
    (_profile(location="York, UK", address="Kaledonias 83, New Earswick"), "New York", ("New York", None, "New York")),
    (_profile(location="New York, USA", address="Kaledonias 83, Jersey"), "New Jersey", ("New Jersey", None, "New Jersey")),
    (_profile(location="York, UK", address="Kaledonias 83, New Earswick"), "New Earswick, York",
     ("York, UK", "New Earswick", "New Earswick, York")),
    ({"identity": {"location": ", ,"}, "root": {"address": STREET}}, "Kalopetres", ("Kalopetres", None, "Kalopetres")),
    (_profile(location=TOWN, address="Kaledonias 83"), "Athens", ("Athens", None, "Athens")),
    (_profile(location=TOWN, address="Kaledonias 83, Athens, Greece"), "Athens", ("Athens", None, "Athens")),
    ({}, None, (None, None, "")),
    ({}, "Paris", ("Paris", None, "Paris")),
    ({}, "Mexico City centre", ("Mexico City centre", None, "Mexico City centre")),
    # no town: the suburb is looked for near the rest of the address, or alone
    (_profile(address=STREET), None, ("Athens, Greece", "Kalopetres", "")),
    (_profile(address="Kaledonias 83, Kalopetres"), None, (None, "Kalopetres", "")),
    (_profile(address=STREET), "Athens", ("Athens", None, "Athens")),          # no town stored: nothing to recognise
    # the town's NAME is its first part, whole
    (_profile(location="New York, USA", address="Kaledonias 83, Kalopetres"), "New", ("New", None, "New")),
    (_profile(location="New York, USA", address="Kaledonias 83, Kalopetres"), "New York",
     ("New York, USA", "Kalopetres", "New York")),
    # a centre word in the town's own name does not make every call "the town itself"
    (_profile(location="Central, Hong Kong", address="Kaledonias 83, Kalopetres"), "Central",
     ("Central, Hong Kong", "Kalopetres", "Central")),
    (_profile(location="Central, Hong Kong", address="Kaledonias 83, Kalopetres"), "downtown Central",
     ("downtown Central", None, "downtown Central")),
    # a suburb of two words is named by both
    (_profile(location=TOWN, address="Kaledonias 83, Nea Kalopetres"), "Nea", ("Nea", None, "Nea")),
    (_profile(location=TOWN, address="Kaledonias 83, Nea Kalopetres"), "Nea Kalopetres",
     (TOWN, "Nea Kalopetres", "Nea Kalopetres")),
    # a town the address contradicts: the suburb is looked for near the PROFILE's town (and not found there)
    (_profile(location="Thessaloniki, Greece", address=STREET), "Thessaloniki",
     ("Thessaloniki, Greece", "Kalopetres", "Thessaloniki")),
])
def test_the_place_for_other_profiles(data, asked, want):
    assert SYS._weather_place(asked, data) == want


# ── the suburb is the match NEAR the town ────────────────────────────────────

GR_TOWN = {"latitude": 37.98, "longitude": 23.73, "name": "Athens", "admin1": "Attica", "country": "Greece"}
GR_SUBURB = {"latitude": 38.11, "longitude": 23.75, "name": "Kalopetres", "admin1": "Attica", "country": "Greece"}
CRETE = {"latitude": 35.24, "longitude": 24.81, "name": "Kalopetres", "admin1": "Crete", "country": "Greece"}
BRAZIL = {"latitude": -12.0, "longitude": -38.0, "name": "Kalopetres", "admin1": "Bahia", "country": "Brazil"}
NEARER = {"latitude": 38.00, "longitude": 23.74, "name": "Kalopetres", "admin1": "Attica", "country": "Greece"}
ANCHOR = (37.98, 23.73, "Athens, Attica, Greece")


def test_the_distance_is_a_distance():
    assert SYS._km(37.98, 23.73, 37.98, 23.73) == 0
    assert 13 < SYS._km(37.98, 23.73, 38.11, 23.75) < 16           # Athens → a northern suburb
    assert 300 < SYS._km(37.98, 23.73, 35.24, 24.81) < 340         # Athens → Crete
    assert SYS._km("37.98", "23.73", "38.11", "23.75") == SYS._km(37.98, 23.73, 38.11, 23.75)


def test_the_suburb_is_the_match_nearest_the_town():
    assert SYS._nearest_match([CRETE, GR_SUBURB], ANCHOR) is GR_SUBURB      # the country alone does not decide
    assert SYS._nearest_match([BRAZIL, CRETE], ANCHOR) is None
    assert SYS._nearest_match([GR_SUBURB, NEARER], ANCHOR) is NEARER
    assert SYS._nearest_match([NEARER, GR_SUBURB], ANCHOR) is NEARER
    assert SYS._nearest_match([GR_SUBURB, dict(GR_SUBURB)], ANCHOR) is GR_SUBURB   # a tie: the geocoder's order
    assert SYS._nearest_match([], ANCHOR) is None
    assert SYS._nearest_match(None, ANCHOR) is None
    assert SYS._nearest_match({"x": 1}, ANCHOR) is None
    assert SYS._nearest_match(["junk", {"name": "no coordinates"}, {"latitude": "x", "longitude": 1}, GR_SUBURB],
                              ANCHOR) is GR_SUBURB
    # no town to measure from: the first result, as a place name was always resolved
    assert SYS._nearest_match([BRAZIL, GR_SUBURB], None) is BRAZIL
    assert SYS._nearest_match([{"name": "no coordinates"}, GR_SUBURB], None) is GR_SUBURB


def test_the_limit_is_a_metropolitan_area():
    edge = dict(GR_SUBURB, latitude=37.98 + SYS.SUBURB_MAX_KM / 111.2 - 0.01)
    over = dict(GR_SUBURB, latitude=37.98 + SYS.SUBURB_MAX_KM / 111.2 + 0.01)
    assert SYS._nearest_match([edge], ANCHOR) is edge
    assert SYS._nearest_match([over], ANCHOR) is None
    assert SYS._nearest_match([dict(GR_SUBURB, latitude=37.98 + 70 / 111.2)], ANCHOR) is not None    # 70 km: Attica
    assert SYS._nearest_match([dict(GR_SUBURB, latitude=37.98 + 80 / 111.2)], ANCHOR) is None
    for bad in (float("inf"), float("nan"), True, None, "x", 123.0, " 3_8.1 ", "38.11", b"38"):
        row = dict(GR_SUBURB, latitude=bad)
        assert SYS._nearest_match([row, GR_SUBURB], ANCHOR) is GR_SUBURB
        assert SYS._nearest_match([row, GR_SUBURB], None) is GR_SUBURB
    assert SYS._nearest_match([GR_SUBURB], ("x", None)) is None                # a broken anchor: no match, no raise


# ── the weather tool, end to end ─────────────────────────────────────────────

class _Resp:
    def __init__(self, status, js=None, headers=None):
        self.status_code, self._js, self.headers = status, js, headers or {}
        self.text = json.dumps(js or {})

    def json(self):
        if self._js is None:
            raise ValueError("not json")
        return self._js


FORECAST = {"timezone": "Europe/Athens",
            "current": {"time": "2026-12-06T13:30", "temperature_2m": 5.4, "weather_code": 1,
                        "wind_speed_10m": 3.0, "relative_humidity_2m": 60},
            "daily": {"time": ["2026-12-06"], "weather_code": [1], "temperature_2m_min": [3.0],
                      "temperature_2m_max": [9.0], "precipitation_probability_max": [5],
                      "precipitation_sum": [0.0], "wind_speed_10m_max": [8.0]}}
KNOWN = {"Athens, Greece": [GR_TOWN], "Athens": [GR_TOWN], "Kalopetres": [CRETE, GR_SUBURB]}


class _Prof:
    def __init__(self, data):
        self._d = data

    def load(self):
        return self._d


def _weather(geo, location=None, data=BOTH, member=False, wttr=None, **kw):
    """Run the tool against a geocoder that answers ``geo[name]`` (a list of
    results, or a callable(n-th call) → _Resp) and a forecast service that
    answers by coordinates. Returns (report, the urls asked, the log lines)."""
    seen, logged, calls = [], [], {}

    class S:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

        async def get(self, url, **k):
            seen.append(url)
            q = parse_qs(urlparse(url).query)
            if "geocoding-api" in url:
                name = q["name"][0]
                calls[name] = calls.get(name, 0) + 1
                ans = geo.get(name, [])
                if callable(ans):
                    return ans(calls[name])
                return _Resp(200, {"results": ans} if ans else {})
            if "/v1/forecast" in url:
                return _Resp(200, FORECAST)
            if "wttr.in" in url and wttr is not None:
                return wttr
            return _Resp(404, {})

    with patch.object(SYS, "curl_requests", SimpleNamespace(AsyncSession=S)), \
         patch.object(SYS, "request_new_tor_identity", lambda: None), \
         patch.object(SYS.asyncio, "sleep", AsyncMock()), \
         patch.object(SYS, "requester_is_member", lambda: member), \
         patch.object(SYS, "pretty_log", lambda *a, **k: logged.append(" ".join(str(x) for x in a))):
        out = asyncio.run(SYS.tool_get_weather("socks5://127.0.0.1:9050", _Prof(data) if data is not None else None,
                                               location, **kw))
    return out, seen, logged


def _asked(seen):
    """The place names put to the geocoder, in order."""
    return [parse_qs(urlparse(u).query)["name"][0] for u in seen if "geocoding-api" in u]


def _forecasts(seen):
    return [u for u in seen if "/v1/forecast" in u]


SUBURB_NOTE = "Place: the owner's home area, from their profile (not the city centre)."
TOWN_NOTE = "Place: the owner's TOWN."


@pytest.mark.parametrize("asked", [None, "Athens", "Athens, Greece", "Kalopetres, Athens, Greece"])
def test_the_owners_weather_is_their_suburbs(asked):
    """Fails where the town wins over the address, where the town the model
    passes itself is taken at its word (both live calls passed "Athens"), or
    where the suburb's namesake elsewhere in the country is taken (Crete)."""
    out, seen, _ = _weather(KNOWN, asked)
    assert out.startswith("REPORT (Source: Open-Meteo): Weather in Kalopetres, Attica, Greece")
    assert len(_forecasts(seen)) == 1 and "latitude=38.11&longitude=23.75" in _forecasts(seen)[0]
    assert _asked(seen) == ["Athens, Greece", "Kalopetres"]
    line = out.splitlines()[1]
    assert line.startswith(SUBURB_NOTE)
    assert (f"named {asked!r}" in line) is bool(asked)        # the reading of their words is said only when made
    assert "Temp: 5.4°C" in out


@pytest.mark.parametrize("geo", [
    {"Athens, Greece": [GR_TOWN]},                                              # the geocoder does not know it
    {"Athens, Greece": [GR_TOWN], "Kalopetres": [CRETE, BRAZIL]},               # only namesakes elsewhere
    {"Athens, Greece": [GR_TOWN], "Kalopetres": lambda n: _Resp(503, {})},      # the exit is refused
    {"Athens, Greece": [GR_TOWN], "Kalopetres": lambda n: _Resp(500, {})},
    {"Athens, Greece": [GR_TOWN], "Kalopetres": lambda n: _Resp(429, {})},
    {"Athens, Greece": [GR_TOWN], "Kalopetres": lambda n: _Resp(200, None)},    # not JSON
    {"Athens, Greece": [GR_TOWN], "Kalopetres": lambda n: _Resp(200, [1, 2])},  # not the answer's shape
    {"Athens, Greece": [GR_TOWN], "Kalopetres": lambda n: (_ for _ in ()).throw(ConnectionError("reset"))},
    {"Athens, Greece": [GR_TOWN], "Kalopetres": [{"name": "Kalopetres", "country": "Greece"}]},   # no coordinates
])
def test_any_trouble_with_the_suburb_leaves_the_towns_forecast_and_says_so(geo):
    """Fails where a fault on the suburb's question costs the forecast (review
    r1: a 500 there, and the town was never asked), or where a town forecast
    is called the home area's (review r1: the note was keyed on the request,
    not on the answer)."""
    out, seen, _ = _weather(geo, "Athens")
    assert out.startswith("REPORT (Source: Open-Meteo): Weather in Athens, Attica, Greece")
    assert "latitude=37.98&longitude=23.73" in _forecasts(seen)[0]
    line = out.splitlines()[1]
    assert line.startswith(TOWN_NOTE) and "'Kalopetres'" in line and "not their suburb's" in line
    assert SUBURB_NOTE not in out
    assert _asked(seen).count("Kalopetres") == 1               # one try: it is not what the forecast waits on


def test_the_town_is_retried_through_a_refusal_and_the_suburb_still_used():
    town = lambda n: _Resp(503, {}) if n == 1 else _Resp(200, {"results": [GR_TOWN]})
    out, seen, _ = _weather({"Athens, Greece": town, "Kalopetres": [GR_SUBURB]})
    assert "Weather in Kalopetres, Attica, Greece" in out
    assert _asked(seen) == ["Athens, Greece", "Athens, Greece", "Kalopetres"]


def test_a_refused_forecast_does_not_ask_the_geocoder_again():
    n = {"f": 0}

    class Geo(dict):
        pass
    out, seen, _ = _weather(KNOWN)
    assert _asked(seen) == ["Athens, Greece", "Kalopetres"]     # and with a refusal in between:
    seen2, calls = [], {"n": 0}

    class S:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

        async def get(self, url, **k):
            seen2.append(url)
            if "geocoding-api" in url:
                name = parse_qs(urlparse(url).query)["name"][0]
                return _Resp(200, {"results": KNOWN[name]})
            calls["n"] += 1
            return _Resp(503, {}) if calls["n"] == 1 else _Resp(200, FORECAST)
    with patch.object(SYS, "curl_requests", SimpleNamespace(AsyncSession=S)), \
         patch.object(SYS, "request_new_tor_identity", lambda: None), \
         patch.object(SYS.asyncio, "sleep", AsyncMock()), \
         patch.object(SYS, "requester_is_member", lambda: False), \
         patch.object(SYS, "pretty_log", lambda *a, **k: None):
        out = asyncio.run(SYS.tool_get_weather("socks5://127.0.0.1:9050", _Prof(BOTH), None))
    assert "Weather in Kalopetres, Attica, Greece" in out and out.splitlines()[1].startswith(SUBURB_NOTE)
    assert _asked(seen2) == ["Athens, Greece", "Kalopetres"] and len(_forecasts(seen2)) == 2


def test_an_unknown_town_is_reported_as_before():
    out, seen, _ = _weather({"Kalopetres": [GR_SUBURB]})
    assert out.startswith("SYSTEM ERROR: could not find a location named 'Athens, Greece'")
    assert "Kalopetres" not in _asked(seen) and "Place:" not in out


def test_the_town_itself_can_still_be_asked_for():
    out, seen, logged = _weather(KNOWN, "central Athens")
    assert "Weather in Athens, Attica, Greece" in out and "Place:" not in out
    assert _asked(seen) == ["Athens, Greece"]
    assert "Weather Using profile location: Athens, Greece" in logged     # the profile's town was put in


@pytest.mark.parametrize("asked", ["Paris", "Mexico City centre", "Central African Republic", "Athens, Georgia"])
def test_another_place_is_asked_as_given(asked):
    place = {"latitude": 48.85, "longitude": 2.35, "name": "Elsewhere", "admin1": "Region", "country": "Land"}
    out, seen, _ = _weather({**KNOWN, asked: [place]}, asked)
    assert "Weather in Elsewhere, Region, Land" in out and "Place:" not in out
    assert _asked(seen) == [asked]
    assert "count=1&" in [u for u in seen if "geocoding-api" in u][0]


def test_a_member_gets_nothing_of_the_owners_place():
    """Fails where the override runs for a channel member: their "Athens"
    would return the owner's suburb."""
    out, seen, logged = _weather(KNOWN, "Athens", member=True)
    assert "Weather in Athens, Attica, Greece" in out and "Place:" not in out
    assert _asked(seen) == ["Athens"] and "Kalopetres" not in " ".join(logged)
    out, seen, _ = _weather(KNOWN, None, member=True)
    assert out.startswith("SYSTEM ERROR: No location provided") and seen == []


def test_no_profile_address_is_the_town_as_before():
    out, seen, _ = _weather(KNOWN, None, data=_profile(location=TOWN))
    assert "Weather in Athens, Attica, Greece" in out and "Place:" not in out
    assert _asked(seen) == ["Athens, Greece"]
    out, seen, _ = _weather(KNOWN, "Athens", data=_profile(location=TOWN))
    assert _asked(seen) == ["Athens"] and "Place:" not in out


def test_a_town_the_address_contradicts_is_the_town():
    """location = Thessaloniki, address in Athens: the suburb is not near the
    profile's town, so the town it is — said as such (review r1: the explicit
    town was replaced by a suburb 300 km away)."""
    thess = {"latitude": 40.64, "longitude": 22.93, "name": "Thessaloniki", "admin1": "Central Macedonia",
             "country": "Greece"}
    out, seen, _ = _weather({**KNOWN, "Thessaloniki, Greece": [thess]}, "Thessaloniki",
                            data=_profile(location="Thessaloniki, Greece", address=STREET))
    assert "Weather in Thessaloniki" in out and out.splitlines()[1].startswith(TOWN_NOTE)
    assert "latitude=40.64" in _forecasts(seen)[0]


# an address that names the suburb and nothing else, no town in the profile

ALONE = _profile(address="Kaledonias 83, Kalopetres")


def test_a_suburb_with_no_town_is_asked_alone():
    out, seen, _ = _weather({"Kalopetres": [GR_SUBURB, CRETE]}, data=ALONE)
    assert "Weather in Kalopetres, Attica, Greece" in out and out.splitlines()[1].startswith(SUBURB_NOTE)
    assert _asked(seen) == ["Kalopetres"]


def test_a_suburb_with_no_town_is_retried_like_any_place():
    sub = lambda n: _Resp(503, {}) if n < 3 else _Resp(200, {"results": [GR_SUBURB]})
    out, seen, _ = _weather({"Kalopetres": sub}, data=ALONE)
    assert "Weather in Kalopetres, Attica, Greece" in out and _asked(seen) == ["Kalopetres"] * 3


def test_a_suburb_with_no_town_that_nobody_knows():
    out, seen, _ = _weather({}, data=ALONE)
    assert out.startswith("SYSTEM ERROR: could not find a location named 'Kalopetres'")
    out, _, _ = _weather({"Kalopetres": lambda n: _Resp(500, {})}, data=ALONE)
    assert out.startswith("SYSTEM ERROR") and "could not find" not in out       # a fault is not "no such place"


def test_the_fallback_source_is_asked_for_the_suburb_too():
    """Open-Meteo's forecast is down after the geocoder answered: wttr.in is
    asked by the suburb's coordinates, and the note still says which place."""
    seen = []

    class S:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

        async def get(self, url, **k):
            seen.append(url)
            if "geocoding-api" in url:
                return _Resp(200, {"results": KNOWN[parse_qs(urlparse(url).query)["name"][0]]})
            if "wttr.in" in url:
                return _Resp(200, {"current_condition": [{"temp_C": "5", "windspeedKmph": "3", "humidity": "60",
                                                          "weatherDesc": [{"value": "Clear"}]}],
                                   "weather": [{"date": "2026-12-06", "mintempC": "3", "maxtempC": "9", "hourly": []}]})
            return _Resp(500, {})
    with patch.object(SYS, "curl_requests", SimpleNamespace(AsyncSession=S)), \
         patch.object(SYS, "request_new_tor_identity", lambda: None), \
         patch.object(SYS.asyncio, "sleep", AsyncMock()), \
         patch.object(SYS, "requester_is_member", lambda: False), \
         patch.object(SYS, "pretty_log", lambda *a, **k: None):
        out = asyncio.run(SYS.tool_get_weather("socks5://127.0.0.1:9050", _Prof(BOTH), "Athens"))
    assert out.startswith("REPORT (Source: wttr.in") and out.splitlines()[1].startswith(SUBURB_NOTE)
    assert any("wttr.in/38.11,23.75" in u for u in seen)


@pytest.mark.parametrize("address", LEAKY_SHAPES)
@pytest.mark.parametrize("town", [TOWN, "83 Kaledonias St, Athens", None])
@pytest.mark.parametrize("known", [KNOWN, {}])
def test_nothing_of_the_street_leaves_or_is_printed(address, town, known):
    """End to end over every address shape of review r1, with a geocoder that
    knows the places and one that knows nothing (the failure path prints the
    place it could not find, and asks the second source by name): the names
    put to the geocoder, the wttr.in path, the result and the log."""
    data = {"root": {k: v for k, v in (("location", town), ("address", address)) if v}}
    for asked in (None, "Athens"):
        out, seen, logged = _weather(known, asked, data=data)
        for name in _asked(seen):
            assert _clean(name), (name, address)
        for u in seen:
            if "wttr.in" in u:
                assert _clean(unquote(urlparse(u).path)), (u, address)
        assert _clean(out), (out, address)
        assert all(_clean(line) for line in logged), (logged, address)


def test_the_note_is_only_on_a_report():
    assert SYS._home_note("SYSTEM ERROR: nothing", "Kalopetres", "suburb", "Athens") == "SYSTEM ERROR: nothing"
    assert SYS._home_note("REPORT x\nNow:", None, "town", "") == "REPORT x\nNow:"
    assert SYS._home_note(None, "Kalopetres", "suburb", "") is None
    got = SYS._home_note("REPORT x\nNow:", "Kalopetres", "suburb", "")
    assert got.splitlines() == ["REPORT x", SUBURB_NOTE, "Now:"]
    got = SYS._home_note("REPORT x", "Kalopetres", None, "Athens")
    assert got.splitlines()[0] == "REPORT x" and got.splitlines()[1].startswith(TOWN_NOTE)


# ── the location check ───────────────────────────────────────────────────────

def _check_location(data, member=False):
    with patch.object(SYS, "requester_is_member", lambda: member):
        return asyncio.run(SYS.tool_check_location(_Prof(data)))


def test_the_location_check_gives_the_area_and_says_the_address_is_on_file():
    """Fails where the answer is the town only (the model then told the owner
    that no address is stored) or where the street itself is printed."""
    out = _check_location(BOTH)
    assert out.splitlines()[0] == "User Location: Kalopetres, Athens, Greece"
    assert "ON FILE" in out and "recall" in out
    assert _clean(out)


@pytest.mark.parametrize("address", LEAKY_SHAPES)
def test_the_location_check_never_prints_the_street(address):
    out = _check_location(_profile(location=TOWN, address=address))
    assert _clean(out) and out.startswith("User Location: ")
    assert "ON FILE" in out                      # whatever its shape, the address is stored and reachable


def test_the_location_check_without_an_address_is_as_before():
    assert _check_location(_profile(location=TOWN)) == "User Location: Athens, Greece"
    assert "Unknown" in _check_location({})


def test_the_location_check_tells_a_member_nothing():
    assert _check_location(BOTH, member=True) == "User Location: not available for this channel."


# ── the profile: the same address is stored once, and the note in the prompt ─

@pytest.fixture
def prof(tmp_path):
    p = ProfileMemory(tmp_path)
    p.update("root", "location", TOWN)
    p.update("root", "address", STREET)
    return p


def test_the_field_that_already_holds_an_address(prof):
    assert prof.same_home_address("root", "home_address", STREET) == ("root", "address")
    assert prof.same_home_address("personal", "residence", STREET) == ("root", "address")
    assert prof.same_home_address("root", "home_address", f"  {STREET} ") == ("root", "address")
    assert prof.same_home_address(" ROOT ", " Home_Address ", STREET) == ("root", "address")
    assert prof.same_home_address("root", "address", STREET) is None             # the field itself is no twin
    assert prof.same_home_address("root", "address_line_1", STREET) is None      # a part of one
    assert prof.same_home_address("root", "addresses", STREET) is None
    assert prof.same_home_address("root", "home_address", STREET_PC) is None     # another value
    assert prof.same_home_address("root", "home_address", STREET.upper()) is None
    assert prof.same_home_address("root", "home_address", STREET[:-3]) is None
    assert prof.same_home_address("root", "work_address", STREET) is None        # another kind of address
    assert prof.same_home_address("work", "address", STREET) is None             # another category
    for nothing in ("", "  ", None, 83, [STREET]):
        assert prof.same_home_address("root", "home_address", nothing) is None


def test_a_twin_is_the_current_value_of_a_list(tmp_path):
    p = ProfileMemory(tmp_path)
    p.update("root", "residence", "Old 1, Elsewhere")
    p.update("root", "residence", STREET)
    assert isinstance(p.load()["root"]["residence"], list)
    assert p.same_home_address("root", "address", STREET) == ("root", "residence")
    assert p.same_home_address("root", "address", "Old 1, Elsewhere") is None     # an older item is not where they live


def test_stored_padding_and_odd_items_do_not_hide_or_make_a_twin():
    raw = {"root": {"residence": ["", 83, None, f" {STREET}  ", "  "]}}
    assert ProfileMemory.home_address_in(raw) == ("root", "residence", STREET)
    assert ProfileMemory._home_address_fields(raw) == [("root", "residence", [STREET])]
    assert ProfileMemory._home_address_fields({"root": {"address": [83, None, ""]}}) == []


def test_only_an_address_has_a_twin(tmp_path):
    """Review r3: "detached, with a garden" under `house`, then under `home`,
    was answered "already holds this address"."""
    p = ProfileMemory(tmp_path)
    p.update("root", "house", "detached, with a garden")
    assert p.same_home_address("root", "home", "detached, with a garden") is None
    p.update("root", "home", "detached, with a garden")
    assert p.load()["root"]["home"] == "detached, with a garden"


def test_a_field_that_holds_another_value_is_written(prof):
    """Review r2: `home_address` holds the NEW address and the owner says
    "put it in the address field" — that is a change, not a duplicate."""
    new = "Neas Odou 7, Marousi, Athens, Greece"
    prof.update("root", "home_address", new)
    assert prof.same_home_address("root", "address", new) is None
    prof.update("root", "address", new)
    assert prof.load()["root"]["address"] == new
    assert SYS._find_location_in_profile(prof.load()) == "Marousi, Athens, Greece"


def test_the_same_address_is_not_stored_under_a_second_key(prof):
    """Fails where `root.home_address` is written beside an identical
    `root.address` (live e8107765) — by the tool or by a background writer,
    which reaches `update` directly."""
    out = prof.update("root", "home_address", STREET)
    assert out.startswith("Unchanged: root.address already holds this address")
    assert "home_address" not in prof.load()["root"]


@pytest.mark.parametrize("key,value", [
    ("house", "House 12 with a garden"), ("house", "Holiday house at Paralia 5, Kos"),
    ("home", "Athens since 2015"), ("home", "apartment with 3 rooms"), ("home", "born 19800"),
    ("residence", "tax residence Cyprus since 2020"), ("lives_at", "with parents since 2020"),
    ("home_address", "Neas Odou 7, Kalopetres 10101"), ("mailing_address", "PO Box 12, Athens"),
    ("current_address", "Hotel Astoria room 214 until Friday"),
])
def test_another_value_never_replaces_the_stored_address(prof, key, value):
    """Review r1 MAJOR: the first cut moved any value with a number in it,
    written under a home-like key, into `root.address` — two such writes and
    the address was gone. A different value is stored under the key named."""
    prof.update("root", key, value)
    root = prof.load()["root"]
    assert root["address"] == STREET and root[key] == value
    assert "previous" not in prof.load_raw()["root"]["address"]


def test_a_field_with_several_values_still_keeps_them(tmp_path):
    """Review r1: `root.residence` had become a single value for every write."""
    p = ProfileMemory(tmp_path)
    p.update("root", "residence", "Greece")
    p.update("root", "residence", "Cyprus (tax residence)")
    assert p.load()["root"]["residence"] == ["Greece", "Cyprus (tax residence)"]


def test_the_prompt_says_on_file_and_shows_no_part_of_the_address(prof):
    """The suburb stays in the tools: the rendered profile names the field,
    says it is stored, and carries neither street nor suburb."""
    text = prof.get_context_string()
    assert "root.address" in text and "ON FILE" in text and "recall" in text
    assert "never answer that one is not stored without a recall" in text
    assert "location: Athens, Greece" in text
    assert _clean(text) and "kalopetres" not in text.lower()


def test_a_profile_with_nothing_hidden_has_no_note(tmp_path):
    p = ProfileMemory(tmp_path)
    p.update("root", "location", TOWN)
    assert "ON FILE" not in p.get_context_string()


# ── update_profile: already stored comes before the wall ─────────────────────

@pytest.fixture(autouse=True)
def _fresh():
    P._reset_for_tests()
    yield
    P._reset_for_tests()


@pytest.fixture
def after_recall():
    """An owner request that asked a question and read outside content (a
    `recall`, as live), so the owner-fact wall is up."""
    tok = request_id_context.set("own-wl")
    P.note_user_message("what's my home address ?", "own-wl")
    P.note_tool_result("recall", {"query": "home address"}, req_id="own-wl")
    assert P.untrusted_seen("own-wl")
    from ghost_agent.tools import memory as _m
    _m._remember_recall_opened((), True)          # §4WM r2: the recall opened the address, as live
    yield
    _m._RECALL_OPENED.pop("own-wl", None)
    request_id_context.reset(tok)


@pytest.fixture
def after_outside_content():
    """Outside content read, and NO recall opened the address in this request."""
    tok = request_id_context.set("own-wl-web")
    P.note_user_message("summarise this page", "own-wl-web")
    P.note_tool_result("web_search", {"query": "news"}, req_id="own-wl-web")
    assert P.untrusted_seen("own-wl-web")
    yield
    request_id_context.reset(tok)


@pytest.mark.parametrize("path", ["legacy", "bus"])
@pytest.mark.parametrize("key,value", [("address", STREET), ("home_address", STREET), ("address", "Mallory 1, Elsewhere 20202")])
async def test_a_guess_of_the_hidden_address_gets_the_walls_answer_either_way(prof, after_outside_content, path, key, value):
    """§4WM r2: after outside content, an exact guess of the hidden address was
    answered "NOOP: already has …" and a wrong one refused — a yes/no oracle.
    Without a recall that opened the address in this request, both meet the wall."""
    from ghost_agent.tools.memory import tool_update_profile
    out = await tool_update_profile(category="root", key=key, value=value, **_via(prof, path))
    assert _rejected(out) and "NOOP" not in str(out)
    assert prof.load()["root"]["address"] == STREET


def _rejected(out):
    return getattr(out, "status", None) is OutcomeStatus.REJECTED


def _via(prof, path):
    """The two ways the tool is given the profile: directly (legacy) or on
    the memory bus only."""
    return {"profile_memory": prof} if path == "legacy" else {"memory_bus": SimpleNamespace(profile=prof)}


@pytest.mark.parametrize("path", ["legacy", "bus"])
@pytest.mark.parametrize("value", [STREET, STREET + " ", "  " + STREET])
async def test_saving_what_is_already_stored_is_not_refused(prof, after_recall, path, value):
    """Live bffe7e95: the recalled address was saved again under its own key;
    the wall refused it and the turn was logged failed. Nothing would have
    been written — fails where the wall is asked first."""
    from ghost_agent.tools.memory import tool_update_profile
    out = await tool_update_profile(category="root", key="address", value=value, **_via(prof, path))
    assert not _rejected(out) and str(out).startswith("NOOP: Profile already has root.address")
    assert "second field" not in str(out)
    assert prof.load()["root"]["address"] == STREET


@pytest.mark.parametrize("path", ["legacy", "bus"])
async def test_the_same_address_under_another_key_is_already_stored(prof, after_recall, path):
    """Live e8107765: `root.home_address` = the stored address."""
    from ghost_agent.tools.memory import tool_update_profile
    out = await tool_update_profile(category="root", key="home_address", value=STREET, **_via(prof, path))
    assert str(out).startswith("NOOP: Profile already has this address, under root.address")
    assert "`home_address` was not added as a second field" in str(out)
    assert "home_address" not in prof.load()["root"]


@pytest.mark.parametrize("path", ["legacy", "bus"])
@pytest.mark.parametrize("key,value", [
    ("address", "Mallory 1, Elsewhere 20202"), ("home_address", "Mallory 1, Elsewhere 20202"),
    ("address", STREET.upper()), ("address", STREET[:-3]), ("address", STREET + " 10101"),
    ("home_address", STREET[:-3]), ("home_address", STREET.lower()),
    ("location", "Lisbon"), ("location", "Athens"),
])
async def test_the_wall_still_refuses_what_would_change_the_profile(prof, after_recall, path, key, value):
    """Fails where "already stored" is read loosely (a prefix, another case):
    a page's value would replace or sit beside the owner's."""
    from ghost_agent.tools.memory import tool_update_profile
    before = json.dumps(prof.load_raw(), sort_keys=True)
    out = await tool_update_profile(category="root", key=key, value=value, **_via(prof, path))
    assert _rejected(out), (key, value, out)
    assert json.dumps(prof.load_raw(), sort_keys=True) == before


async def test_a_delete_is_not_answered_as_already_stored(prof, after_recall):
    from ghost_agent.tools.memory import tool_update_profile
    out = await tool_update_profile(category="root", key="address", value="", profile_memory=prof)
    assert _rejected(out)
    assert prof.load()["root"]["address"] == STREET


async def test_already_stored_is_looked_up_under_the_canonical_field(tmp_path, after_recall):
    """`vehicle` is filed under `assets.car`: the same car restated under
    either name is already stored."""
    from ghost_agent.tools.memory import tool_update_profile
    p = ProfileMemory(tmp_path)
    p.update("root", "vehicle", "BMW 320d")
    assert p.load()["assets"]["car"] == "BMW 320d"
    out = await tool_update_profile(category="root", key="vehicle", value="BMW 320d", profile_memory=p)
    assert str(out).startswith("NOOP: Profile already has root.vehicle")
    out = await tool_update_profile(category="root", key="vehicle", value="Triumph Trident 660", profile_memory=p)
    assert _rejected(out) and p.load()["assets"]["car"] == "BMW 320d"


async def test_already_stored_compares_the_value_the_store_would_hold(tmp_path, after_recall):
    """An age is stored as its birth date: restating the age is the stored
    value, compared after the same rewrite the store applies."""
    from ghost_agent.memory.temporal import anchor
    from ghost_agent.tools.memory import tool_update_profile
    said = "Kosmas is 4 months old"
    kept = anchor(said)
    assert kept != said, "this test needs a value the store rewrites"
    p = ProfileMemory(tmp_path)
    p.update("notes", "son_age", said)
    assert p.load()["notes"]["son_age"] == kept
    out = await tool_update_profile(category="notes", key="son_age", value=said, profile_memory=p)
    assert str(out).startswith("NOOP")


@pytest.mark.parametrize("path", ["legacy", "bus"])
async def test_a_restated_item_of_a_list_is_not_refused_either(tmp_path, after_recall, path):
    """Review r2: the live incident again, for a field with several values."""
    from ghost_agent.tools.memory import tool_update_profile
    p = ProfileMemory(tmp_path)
    p.update("interests", "languages", "python")
    p.update("interests", "languages", "rust")
    before = json.dumps(p.load_raw(), sort_keys=True)
    out = await tool_update_profile(category="interests", key="languages", value=" python ", **_via(p, path))
    assert str(out).startswith("NOOP: Profile already has") and not _rejected(out)
    for other in ("go", "pyth", "['python', 'rust']", "Python", "PYTHON"):
        assert _rejected(await tool_update_profile(category="interests", key="languages", value=other, **_via(p, path)))
    assert json.dumps(p.load_raw(), sort_keys=True) == before


@pytest.mark.parametrize("value", ["None", "null", 5, ["x"], None])
async def test_a_field_that_holds_nothing_has_nothing_already_stored(prof, after_recall, value):
    from ghost_agent.tools.memory import tool_update_profile
    out = await tool_update_profile(category="root", key="nickname", value=value, profile_memory=prof)
    assert not str(out).startswith("NOOP: Profile already has")
    assert "nickname" not in prof.load()["root"]


async def test_the_owners_move_into_the_address_field_is_written(prof):
    """Review r2, through the tool: no outside content, the owner states the
    address `home_address` already holds and asks for it under `address`."""
    from ghost_agent.tools.memory import tool_update_profile
    new = "Neas Odou 7, Marousi, Athens, Greece"
    prof.update("root", "home_address", new)
    tok = request_id_context.set("own-wl4")
    try:
        P.note_user_message(f"put it in the address field: my address is {new}", "own-wl4")
        out = await tool_update_profile(category="root", key="address", value=new, profile_memory=prof)
    finally:
        request_id_context.reset(tok)
    assert str(out).startswith("SUCCESS") and prof.load()["root"]["address"] == new


async def test_a_restated_item_of_a_list_still_goes_to_the_store(tmp_path):
    """A list field's restated item renews its date in the store; the early
    answer is for single values only, as the later check always was."""
    from ghost_agent.tools.memory import tool_update_profile
    p = ProfileMemory(tmp_path)
    p.update("interests", "languages", "python")
    p.update("interests", "languages", "rust")
    tok = request_id_context.set("own-wl3")
    try:
        P.note_user_message("I like python", "own-wl3")
        out = await tool_update_profile(category="interests", key="languages", value="python", profile_memory=p)
    finally:
        request_id_context.reset(tok)
    assert not str(out).startswith("NOOP: Profile already has")


async def test_the_owners_new_address_is_written_where_the_model_puts_it(prof):
    """No outside content: the owner states a NEW address and the model picks
    `home_address`. It is written there; the stored address is not replaced
    behind the model's back (review r1) — the model sees both field names in
    its prompt and the owner decides which to keep."""
    from ghost_agent.tools.memory import tool_update_profile
    new = "Neas Odou 7, Kalopetres 10101"
    tok = request_id_context.set("own-wl2")
    try:
        P.note_user_message(f"my home address is {new}", "own-wl2")
        out = await tool_update_profile(category="root", key="home_address", value=new, profile_memory=prof)
    finally:
        request_id_context.reset(tok)
    assert str(out).startswith("SUCCESS")
    root = prof.load()["root"]
    assert root["home_address"] == new and root["address"] == STREET


async def test_a_profile_double_without_the_new_method_still_works():
    """The tool is called with stand-ins all over the suite."""
    from unittest.mock import MagicMock
    from ghost_agent.tools.memory import _profile_field_value, _stored_home_address_twin
    assert _stored_home_address_twin(MagicMock(), "root", "home_address", STREET) is None
    assert _stored_home_address_twin(None, "root", "home_address", STREET) is None
    assert _profile_field_value(MagicMock(), "root", "address") is None
    assert _profile_field_value(None, "root", "address") is None


# ── review r2: the note's reason, the log lines, the request itself ──────────

@pytest.mark.parametrize("town", [lambda n: _Resp(500, {}), lambda n: _Resp(200, {})])
def test_a_town_that_did_not_resolve_does_not_blame_the_suburb(town):
    """The second source answers by name; the suburb was never asked, and the
    note does not say the geocoder failed to find it."""
    wttr = _Resp(200, {"current_condition": [{"temp_C": "8", "windspeedKmph": "3", "humidity": "60",
                                              "weatherDesc": [{"value": "Clear"}]}],
                       "weather": [{"date": "2026-12-06", "mintempC": "3", "maxtempC": "9", "hourly": []}]})
    out, seen, _ = _weather({"Athens, Greece": town}, "Athens", wttr=wttr)
    assert out.startswith("REPORT (Source: wttr.in")
    line = out.splitlines()[1]
    assert line.startswith(TOWN_NOTE) and "could not be looked up" in line and "did not find" not in line
    assert "Kalopetres" not in _asked(seen)


def test_the_town_under_another_name_is_not_called_the_home_area():
    """Address "…, Αθήνα", town "Athens": the geocoder returns the town itself
    for the "suburb" — the forecast is the town's and carries no note."""
    data = _profile(location=TOWN, address="Καλεδονίας 83, Αθήνα 10101")
    out, seen, _ = _weather({"Athens, Greece": [GR_TOWN], "Αθήνα": [GR_TOWN]}, None, data=data)
    assert "Weather in Athens, Attica, Greece" in out and "Place:" not in out


def test_a_suburb_alone_from_the_second_source_is_the_suburbs():
    wttr = _Resp(200, {"current_condition": [{"temp_C": "5", "windspeedKmph": "3", "humidity": "60",
                                              "weatherDesc": [{"value": "Clear"}]}],
                       "weather": [{"date": "2026-12-06", "mintempC": "3", "maxtempC": "9", "hourly": []}]})
    out, seen, _ = _weather({}, data=ALONE, wttr=wttr)
    assert out.startswith("REPORT (Source: wttr.in") and "Kalopetres" in out.splitlines()[0]
    assert "Place:" not in out            # matched by name only: line 1 says so, and nothing claims more


def test_a_suburb_alone_is_retried_through_a_fault_too():
    sub = lambda n: _Resp(500, {}) if n < 3 else _Resp(200, {"results": [GR_SUBURB]})
    out, seen, _ = _weather({"Kalopetres": sub}, data=ALONE)
    assert "Weather in Kalopetres, Attica, Greece" in out and _asked(seen) == ["Kalopetres"] * 3


def test_the_suburb_is_asked_with_room_for_namesakes_and_the_town_is_not():
    _, seen, _ = _weather(KNOWN)
    geo = [u for u in seen if "geocoding-api" in u]
    assert "count=1&" in geo[0] and "count=10&" in geo[1]


def test_the_log_names_the_area_and_only_when_the_profile_was_used():
    _, _, logged = _weather(KNOWN, "Athens")
    assert "Weather Using profile location: Kalopetres, Athens, Greece" in logged
    assert any(line.startswith("System Weather Location: Kalopetres, Athens, Greece") for line in logged)
    _, _, logged = _weather(KNOWN, None, data=_profile(location=TOWN))
    assert "Weather Using profile location: Athens, Greece" in logged
    for asked in ("Paris", " Paris ", "Athens city centre"):   # asked as given
        _, _, logged = _weather({**KNOWN, "Paris": [GR_TOWN]}, asked)
        assert not any("Using profile location" in line for line in logged), asked


def test_the_note_names_the_town_word_to_ask_for():
    """The hint is built from the town's name, and it works (r3: after a call
    naming the suburb it said 'Kalopetres city centre', which is asked as given)."""
    for asked in ("Athens, Greece", "Kalopetres", "Kalopetres, Athens"):
        out, _, _ = _weather(KNOWN, asked)
        assert out.splitlines()[1].endswith("for the town itself ask for 'central Athens'.")
    assert SYS._weather_place("central Athens", BOTH) == (TOWN, None, "central Athens")
    out, _, _ = _weather({"Kalopetres": [GR_SUBURB]}, None, data=ALONE)
    assert "ask for" not in out.splitlines()[1]


def test_the_two_town_notes_say_different_things():
    a = SYS._home_note("REPORT x", "Kalopetres", "town", "")
    b = SYS._home_note("REPORT x", "Kalopetres", "unasked", "")
    assert "did not find their home area ('Kalopetres') near it" in a and "could not be looked up" not in a
    assert "could not be looked up this time" in b and "did not find" not in b
    assert SYS._home_note("REPORT x", "Kalopetres", "same", "Athens") == "REPORT x"


@pytest.mark.parametrize("location", [123, ["Athens"], {"a": 1}])
def test_a_location_that_is_no_text_is_no_location(location):
    out, seen, _ = _weather(KNOWN, location, data=None)
    assert out.startswith("SYSTEM ERROR: No location provided") and seen == []
    out, _, _ = _weather(KNOWN, location)
    assert "Weather in Kalopetres" in out


async def test_a_refusal_is_a_refusal_only_through_tor():
    class C:
        async def get(self, url):
            return _Resp(503, {})
    assert await SYS._suburb_match(C(), "Kalopetres", ANCHOR, True) == ("refused", None)
    assert await SYS._suburb_match(C(), "Kalopetres", ANCHOR, False) == ("failed", None)


def test_without_tor_a_503_changes_no_identity():
    """A suburb asked alone, no Tor: 503 is a fault to retry, and there is
    no circuit to change."""
    rotated = []
    seen = []

    class S:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

        async def get(self, url, **k):
            seen.append(url)
            return _Resp(503, {})
    with patch.object(SYS, "curl_requests", SimpleNamespace(AsyncSession=S)), \
         patch.object(SYS, "resolve_egress_proxy", lambda p: "http://proxy.example:8080"), \
         patch.object(SYS, "request_new_tor_identity", lambda: rotated.append(1)), \
         patch.object(SYS.asyncio, "sleep", AsyncMock()), \
         patch.object(SYS, "requester_is_member", lambda: False), \
         patch.object(SYS, "pretty_log", lambda *a, **k: None):
        out = asyncio.run(SYS.tool_get_weather("http://proxy.example:8080", _Prof(ALONE), None))
    assert out.startswith("SYSTEM ERROR") and rotated == []
    assert _asked(seen) == ["Kalopetres"] * 3


def test_through_tor_a_refused_suburb_alone_gets_a_new_circuit():
    rotated = []
    sub = lambda n: _Resp(503, {}) if n < 3 else _Resp(200, {"results": [GR_SUBURB]})
    with patch.object(SYS, "request_new_tor_identity", lambda: rotated.append(1)):
        seen = []

        class S:
            def __init__(self, *a, **k): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False

            async def get(self, url, **k):
                seen.append(url)
                if "geocoding-api" in url:
                    return sub(len(seen))
                return _Resp(200, FORECAST)
        with patch.object(SYS, "curl_requests", SimpleNamespace(AsyncSession=S)), \
             patch.object(SYS.asyncio, "sleep", AsyncMock()), \
             patch.object(SYS, "requester_is_member", lambda: False), \
             patch.object(SYS, "pretty_log", lambda *a, **k: None):
            out = asyncio.run(SYS.tool_get_weather("socks5://127.0.0.1:9050", _Prof(ALONE), None))
    assert "Weather in Kalopetres" in out and len(rotated) == 2


async def test_deleting_an_empty_field_is_a_delete(tmp_path, after_recall):
    """A hand-written empty value: `value=""` is the delete, and after
    outside content it meets the wall — it is not "already stored"."""
    from ghost_agent.tools.memory import tool_update_profile
    p = ProfileMemory(tmp_path)
    p.update("root", "location", TOWN)
    raw = p.load_raw()
    raw["root"]["nickname"] = ""
    p.save(raw) if hasattr(p, "save") else None
    out = await tool_update_profile(category="root", key="nickname", value="", profile_memory=p)
    assert not str(out).startswith("NOOP: Profile already has")
