"""§4WO — the address patterns (markup between street and number; the suburb
beside a masked street in STORED text) and the postcode restore script.
Fictional owner data: Elena, "Kaledonias 83, Kalopetres 10101, Athens, Greece"."""
import importlib.util
import json
from pathlib import Path

import pytest

from ghost_agent.memory.egress import address_patterns, locality, scrub_text
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.recall_rules import owner_index

ADDR = "Kaledonias 83, Kalopetres 10101, Athens, Greece"


def _index(tmp_path, addr=ADDR):
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "address", addr)
    assert pm.is_on_demand("root", "address")
    return owner_index(pm)


# ── (b) markup between street and number — shared with egress ──────────────

@pytest.mark.parametrize("text", ["**Kaledonias** 83", "*Kaledonias* 83", "Kaledonias **83**",
                                  "| Kaledonias | 83 |", "<b>Kaledonias</b> 83",
                                  "`Kaledonias` 83", "83 | Kaledonias"])
def test_markup_between_street_and_number_is_masked(tmp_path, text):
    """world: a model writes tables and bold — "**Kaledonias** 83" kept street and number."""
    assert "Kaledonias" not in _index(tmp_path).scrub_hidden(text)
    got = scrub_text(text, address_patterns([ADDR]), "[x]")
    assert got is not None and "Kaledonias" not in got        # egress too


@pytest.mark.parametrize("text", ["Kaledonias street is closed", "83 people came", "a **bold** 83% claim",
                                  "Kaledonias and 83 others"])
def test_markup_rule_does_not_reach_ordinary_text(tmp_path, text):
    assert scrub_text(text, address_patterns([ADDR]), "[x]") is None


# ── (a) the suburb beside a masked street, stored text only ─────────────────

@pytest.mark.parametrize("text", ["meet at Kaledonias 83, Kalopetres, Athens", "Kaledonias 83,Kalopetres 10101",
                                  "Elena\nKaledonias 83\nKalopetres 10101", "Kaledonias 83 Kalopetres 10101",
                                  "Kalopetres 10101", "send it to Kalopetres, Kaledonias 83"])
def test_the_suburb_touching_the_masked_address_goes_with_it(tmp_path, text):
    """world: "Kaledonias 83, Kalopetres, Athens" was stored "[home address], Kalopetres, Athens"."""
    got = _index(tmp_path).scrub_hidden(text)
    assert "Kalopetres" not in got and "Kaledonias" not in got, got


@pytest.mark.parametrize("text", ["weather in Kalopetres today", "Kalopetres is a nice suburb",
                                  "pharmacies near Kalopetres"])
def test_the_suburb_alone_is_kept(tmp_path, text):
    """The suburb on its own is the area (§4WL weather/location use it) — not masked."""
    assert _index(tmp_path).scrub_hidden(text) == text


def test_the_city_after_the_suburb_is_kept(tmp_path):
    got = _index(tmp_path).scrub_hidden("meet at Kaledonias 83, Kalopetres, Athens")
    assert got.endswith("Athens") and got.count("[home address]") == 1, got


def test_egress_keeps_the_suburb_for_local_search():
    """§4LB r3: outbound search gets the SUBURB in place of the street — unchanged."""
    assert locality(ADDR) == "Kalopetres, Athens, Greece"


def test_an_address_without_a_suburb_absorbs_nothing_by_mistake(tmp_path):
    ix = _index(tmp_path, "Kaledonias 83")
    assert ix.scrub_hidden("Athens, Kaledonias 83") == "Athens, [home address]"


# ── the postcode restore ────────────────────────────────────────────────────

_SPEC = importlib.util.spec_from_file_location(
    "restore_4wo_postcode", Path(__file__).resolve().parents[1] / "scripts" / "restore_4wo_postcode.py")
restore = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(restore)


@pytest.mark.parametrize("cur,prev,want", [
    ("Kaledonias 83, Kalopetres, Athens, Greece", "Kaledonias 83 Kalopetres 10101, Athens, Greece",
     "Kaledonias 83, Kalopetres 10101, Athens, Greece"),
    ("Kaledonias 83, Kalopetres", "Kaledonias 83, Kalopetres 101 01", "Kaledonias 83, Kalopetres 101 01"),
])
def test_restore_puts_the_postcode_after_the_part_it_followed(cur, prev, want):
    assert restore.restored(cur, prev) == (want, "")


@pytest.mark.parametrize("cur,prev", [
    ("Kaledonias 83, Kalopetres 10101", "Kaledonias 83 Kalopetres 10101"),          # already there
    ("Papyrou 4, Patras", "Kaledonias 83 Kalopetres 10101"),                         # a different address
    ("Kaledonias 83, Kalopetres", "Kaledonias 83 Kalopetres"),                       # no postcode before
    ("Kaledonias 83, Kalopetres", "Kaledonias 83 10101 Kalopetres 10102"),           # two postcodes
])
def test_restore_refuses_any_other_shape(cur, prev):
    new, why = restore.restored(cur, prev)
    assert new is None and why


def test_restore_writes_once_keeps_the_field_hidden_and_prints_no_value(tmp_path, monkeypatch, capsys):
    mem = tmp_path / "system" / "memory"
    mem.mkdir(parents=True)
    pm = ProfileMemory(mem)
    pm.update("root", "address", "Kaledonias 83 Kalopetres 10101, Athens, Greece")
    pm.update("root", "address", "Kaledonias 83, Kalopetres, Athens, Greece")
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    assert restore.main(["--apply"]) == 0
    out = capsys.readouterr().out
    assert "Kaledonias" not in out and "10101" not in out and "Kalopetres" not in out
    item = json.loads((mem / "user_profile.json").read_text())["root"]["address"]
    assert item["v"] == "Kaledonias 83, Kalopetres 10101, Athens, Greece"
    assert ProfileMemory(mem).is_on_demand("root", "address")
    assert restore.main(["--apply"]) == 1                     # a second run refuses


def test_restore_dry_run_writes_nothing(tmp_path, monkeypatch):
    mem = tmp_path / "system" / "memory"
    mem.mkdir(parents=True)
    pm = ProfileMemory(mem)
    pm.update("root", "address", "Kaledonias 83 Kalopetres 10101, Athens, Greece")
    pm.update("root", "address", "Kaledonias 83, Kalopetres, Athens, Greece")
    before = (mem / "user_profile.json").read_bytes()
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    assert restore.main([]) == 0
    assert (mem / "user_profile.json").read_bytes() == before


# ── r1 ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", ["caledonia_rank(83)", "Caledonia (83 km)", "Caledonia: 83%", "Kaledonias 83%",
                                  "Kaledonias **83%** turnout"])
def test_r1_code_and_percentages_are_not_an_address(text):
    """r1 world: "(" and ":" in the separator matched code and prose; "83%" is a figure."""
    assert scrub_text(text, address_patterns([ADDR]), "[x]") is None


def test_r1_a_long_hash_run_stays_fast():
    import time
    t = time.time()
    scrub_text("Kaledonias " + "#" * 20000, address_patterns([ADDR]), "[x]")
    assert time.time() - t < 1.0


def test_r1_with_no_suburb_the_city_is_kept(tmp_path):
    """r1 world: "Kaledonias 83, Athens" — the city was taken as the suburb and absorbed."""
    ix = _index(tmp_path, "Kaledonias 83, Athens, Greece")
    assert ix.scrub_hidden("meet at Kaledonias 83, Athens") == "meet at [home address], Athens"


@pytest.mark.parametrize("text,keep", [
    ("my address is Kaledonias 83.\n\nKalopetres municipality announced roadworks", "Kalopetres municipality"),
    ("Road works in Kalopetres. Kaledonias 83 is fine", "Road works in Kalopetres."),
])
def test_r1_absorption_stays_within_the_sentence(tmp_path, text, keep):
    assert keep in _index(tmp_path).scrub_hidden(text)


def test_r1_a_longer_word_starting_with_the_suburb_is_kept(tmp_path):
    ix = _index(tmp_path, "Kaledonias 83, Park 10101, Athens")
    assert ix.scrub_hidden("Kaledonias 83 parking is free") == "[home address] parking is free"


def test_r1_restore_refuses_a_different_house_number():
    assert restore.restored("Kaledonias 8, Kalopetres", "Kaledonias 83 Kalopetres 10101")[0] is None


# ── r2 ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", ["Kaledonias#83", "83#Kaledonias", "Kaledonias st#83", "Kaledonias ## 83",
                                  "Kaledonias 83%2C Kalopetres 10101", "maps?q=Kaledonias 83%2C+Athens 10101",
                                  "Kaledonias_83"])
def test_r2_forms_the_original_caught_are_still_caught(text):
    """r2 world: "#" out of the separator lost "Kaledonias#83"; the "%" rule lost "83%2C"."""
    got = scrub_text(text, address_patterns([ADDR]), "[x]")
    assert got is not None and "Kaledonias" not in got, got


@pytest.mark.parametrize("ch", ["#", "_", "*", "|", " "])
def test_r2_runs_stay_linear(ch):
    import time
    t = time.time()
    scrub_text("Kaledonias " + ch * 20000, address_patterns([ADDR]), "[x]")
    assert time.time() - t < 1.0


@pytest.mark.parametrize("addr,text,want", [
    ("Kaledonias 83, Athens 10101, Greece", "meet at Kaledonias 83, Athens", "meet at [home address], Athens"),
    ("Kaledonias 83, 10101 Athens, Greece", "meet at Kaledonias 83, Athens", "meet at [home address], Athens"),
])
def test_r2_a_city_holding_the_postcode_is_kept(tmp_path, addr, text, want):
    assert _index(tmp_path, addr).scrub_hidden(text) == want


def test_r2_absorption_leaves_no_debris_and_stops_at_clauses(tmp_path):
    ix = _index(tmp_path)
    assert ix.scrub_hidden("Kaledonias 83 (Kalopetres) Athens") == "[home address] (Kalopetres) Athens"
    assert ix.scrub_hidden("go to Kaledonias 83; Kalopetres next") == "go to [home address]; Kalopetres next"


def test_r2_restore_refuses_a_postcode_before_its_place():
    assert restore.restored("Kaledonias 83, Athens, Greece", "Kaledonias 83, 10101 Athens, Greece")[0] is None


# ── r3 ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,keep", [
    ("Elena asked: deliver to Kaledonias 83 + Kalopetres tomorrow; C++ notes follow.", "C++ notes follow."),
    ("Opened maps for Kaledonias 83%20Kalopetres, then wrote a summary.\nLine two.", "then wrote a summary.\nLine two."),
])
def test_r3_the_suburb_pass_never_re_encodes_the_text(tmp_path, text, keep):
    """r3 world: the suburb pass went through the URL-decode branch and re-encoded the
    whole stored episode text ("C++" became "C  ", newlines "%0A")."""
    got = _index(tmp_path).scrub_hidden(text)
    assert keep in got and "Kaledonias" not in got, got


def test_r3_restore_matches_the_part_as_a_whole_word():
    assert restore.restored("Kaledonias 83, Petres, Athens", "Kaledonias 83 Petres, Kalopetres 10101, Athens")[0] is None


# ── battery: one pin per surviving mutant ───────────────────────────────────

def test_m_a_stem_glued_underscore_run_stays_linear():
    """B8: the street's ending as "\\w*" also takes "_" — a "_" run glued to the stem went quadratic."""
    import time
    t = time.time()
    scrub_text("Kaledonias" + "_" * 20000, address_patterns([ADDR]), "[x]")
    assert time.time() - t < 1.0


def test_m_a_longer_word_starting_with_a_listed_suburb_is_kept(tmp_path):
    """A4: "Park" (a real suburb part: city and country after it) must not take "parking"."""
    ix = _index(tmp_path, "Kaledonias 83, Park 10101, Athens, Greece")
    assert ix.scrub_hidden("Kaledonias 83, Park") == "[home address]"          # the suburb itself goes
    assert ix.scrub_hidden("Kaledonias 83 parking is free") == "[home address] parking is free"


def test_m_a_repeated_suburb_folds_into_one_placeholder(tmp_path):
    """A6: one pass left "[home address] [home address]"-style debris for a suburb written twice."""
    assert _index(tmp_path).scrub_hidden("Kalopetres Kalopetres Kaledonias 83") == "[home address]"


def test_m_a_short_suburb_is_never_absorbed(tmp_path):
    """A7: a suburb under 4 letters would take ordinary words ("Agi" → "agile")."""
    ix = _index(tmp_path, "Kaledonias 83, Agi 10101, Athens, Greece")
    assert ix.scrub_hidden("Kaledonias 83 agile team") == "[home address] agile team"


def test_m_a_part_without_street_or_postcode_names_no_suburb(tmp_path):
    """A8: the suburb is read only from the part holding the street or postcode; without a
    postcode nothing is absorbed (stated limit) — a bare part is not guessed as the suburb."""
    ix = _index(tmp_path, "Kaledonias 83, Kalopetres, Athens, Greece")
    assert ix.scrub_hidden("Kaledonias 83, Kalopetres") == "[home address], Kalopetres"


def test_m_the_suburb_on_the_next_line_goes_with_it(tmp_path):
    """A9: the line-per-part form without the postcode on the suburb's line."""
    assert _index(tmp_path).scrub_hidden("Kaledonias 83\nKalopetres\nAthens") == "[home address]\nAthens"


def test_m_restore_refuses_two_postcodes_in_previous():
    """C1: two postcodes in previous — which one is the address's is unknown."""
    assert restore.restored("Kaledonias 83, Kalopetres, Athens",
                            "Kaledonias 83 Kalopetres 10101, Athens 10102")[0] is None


def test_m_restore_refuses_when_current_already_holds_the_postcode():
    """C2: the postcode is already in the current value (in another part) — never twice."""
    assert restore.restored("Kaledonias 83, Kalopetres, Athens, 10101",
                            "Kaledonias 83 Kalopetres 10101, Athens")[0] is None


def test_m_restore_refuses_a_home_with_no_profile(tmp_path, monkeypatch):
    """C6: a wrong GHOST_HOME must not create an empty profile there."""
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    with pytest.raises(SystemExit, match="no profile"):
        restore.main(["--apply"])
    monkeypatch.delenv("GHOST_HOME")
    with pytest.raises(SystemExit, match="GHOST_HOME"):
        restore.main(["--apply"])
    assert not (tmp_path / "system" / "memory" / "user_profile.json").exists()
