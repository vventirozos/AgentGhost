#!/usr/bin/env python3
r"""§4WL battery — the owner's home area in the weather and location tools; the same address stored once;
"already stored" answered before the outside-content wall. A no-op control must SURVIVE, a known-bad control must DIE.
      python3 scripts/mutate_4wl.py [-jN] [all|rerun K1 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SY = "src/ghost_agent/tools/system.py"
EG = "src/ghost_agent/memory/egress.py"
PR = "src/ghost_agent/memory/profile.py"
ME = "src/ghost_agent/tools/memory.py"

MEMBER = """    if profile_memory and not requester_is_member():   # a member's "weather?" gets no owner location (R3)"""
LOGIF = """            if _suburb or (place and place != asked):"""
LOGLOC = """    pretty_log("System Weather", f"Location: {label or location}{' · hourly' if hourly else ''}", icon=Icons.TOOL_SEARCH)"""
NOLOC = """    if not location and not suburb:"""
NOTE = """    return _home_note(report, suburb, used, asked, hint)"""
NOTEIF = """    if not suburb or not isinstance(report, str) or not report.startswith("REPORT"):"""
NSUB = """    if used == "suburb":
        note = "Place: the owner's home area"""
NASK = """        if asked:
            note += f" The call named"""
NWORD = """            note += f"; for the town itself ask for '{hint}'." if hint else \".\""""
NTOWN = """    elif used == "town":"""
NSAME = """    elif used == "same":
        return report"""
CNT = """               f"&count=10&language=en&format=json")"""
SREF = """        if resp.status_code in [401, 403, 503] and tor:
            return "refused", None"""
S200 = """        if resp.status_code != 200:
            return "failed", None"""
SNONE = """        if res is None:
            return "ok", None"""
SSAME = """        if anchor is not None and _km(anchor[0], anchor[1], res["latitude"], res["longitude"]) < 1.0:"""
USED0 = """    used = "unasked"       # →"""
PLACE = """                    place = anchor
                    if suburb:"""
TORARG = """                        _st, _sub = await _suburb_match(client, suburb, anchor, mode == "TOR")"""
FOUND = """                            place, used = _sub, "suburb\""""
UMAP = """                            used = {"ok": "town", "same": "same"}.get(_st, "unasked")"""
ALONE_OK = """                        elif _st == "ok":
                            geo_not_found = True"""
ALONE_ROT = """                            if _st == "refused":
                                await asyncio.to_thread(request_new_tor_identity)
                                await asyncio.sleep(5)
                            continue"""
WTTR = """        location, used = suburb, "same\""""
TDIG = """    if any(ch.isdigit() for ch in text):
        return ", ".join(home_area_parts(text)) or None"""
TLAST = """        value = next((x for x in reversed(value) if isinstance(x, str) and x.strip()), None)"""
P1 = """        if _town_only(loc):                      # a value that is no place: the next one is tried
            return _town_only(loc)"""
P2 = """                if kl in search_keys and isinstance(v, str) and _town_only(v, hidden=kl in ("residence", "home")):
                    return _town_only(v, hidden=kl in ("residence", "home"))"""
SUBTOWN = """    if sub_w <= set(_words(town)) or (town_name and town_name <= sub_w):     # "Athens Greece" beside town "Athens\""""
SUB0 = """        return None
    return parts[0]"""
AREA = """    return ", ".join(x for x in (suburb, town) if x)"""
AREAREST = """        town = ", ".join(home_area_parts(ProfileMemory.home_address_in(data)[2])[1:])"""
FIND = """    loc = _home_area(data) or _profile_town(data)"""
REL = """            if str(cat).strip().lower() == "relationships":
                continue"""
AKEY = """                if re.fullmatch(r"(?:(?:home|work|office|street|postal|mailing|billing|current|permanent)_?)?address","""
AFALL = """                                str(k).strip().lower()) and _town_only(v, hidden=True):
                    return _town_only(v, hidden=True)"""
WNOASK = """    if not asked:
        if suburb:
            return _home_anchor(data), suburb, \"\""""
WDIG = """    if not town or any(ch.isdigit() for ch in asked):"""
CMARK = """_CENTRE_MARK = frozenset({"centre", "center", "central", "downtown", "kentro"})"""
ANCHOR = """    return ", ".join(home_area_parts(ProfileMemory.home_address_in(data)[2])[1:]) or None"""
MAXKM = """SUBURB_MAX_KM = 75.0"""
KM = """    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))"""
NOANCH = """            if anchor is None:
                return r"""
NEAR = """        if d <= SUBURB_MAX_KM:"""
MIN = """    return min(good)[2] if good else None"""
ONFILE = """            if ProfileMemory.home_address_in(data) is not None:"""
# egress
HOUSE = """_HA_HOUSE = r"\\d{1,3}[^\\W\\d_]?(?: ?- ?\\d{1,3}[^\\W\\d_]?)?\""""
PCODE = """_HA_POSTCODE = r"(?<![\\w])(?:\\d{5}|\\d{3} \\d{2})(?![\\w])\""""
PLACERX = """_HA_PLACE = re.compile(rf"{_HA_WORD}(?: {_HA_WORD}){{0,3}}")"""
NOSTR = """    if not isinstance(value, str):
        return None
    return \"\""""
NFKC = """unicodedata.normalize("NFKC", value) if unicodedata.category(ch) != "Cf")"""
CTRL = """    if any(unicodedata.category(ch)[0] == "C" or (ch.isspace() and ch != " ") for ch in s):
        return []"""
NUMFIRST = """        m = _HA_NUMBER_FIRST.fullmatch(parts[0])
        if not m:
            return []
        chunks = parts[1:]"""
TAIL = """        chunks = [m.group("tail") or ""] + parts[1:]"""
STREETSTOP = """    if any(w in not_a_place - street_words for w in street) or all(w in street_words for w in street):
        return []"""
# profile
KEYRX = """        r"^(?:(?:home|street|residential)_?)?address$|^home_?addr$|^addr$\""""
KEYRX2 = """        r"|^(?:home|house|residence|domicile|lives_?at)$")"""
OWNERCAT = """            if str(cat).strip().lower() not in _OWNER_CATEGORIES or not isinstance(sub, dict):
                continue"""
VALS = """                vals = [x.strip() for x in (v if isinstance(v, list) else [v]) if isinstance(x, str) and x.strip()]"""
HLAST = """            v = next((x for x in reversed(vals) if address_patterns([x])), None)"""
HSORT = """                found.append(((str(k).strip().lower() != "address", str(cat).strip().lower() != "root"),"""
TWANT = """            if not want or cat not in _OWNER_CATEGORIES or not self._HOME_ADDRESS_KEY.search(k):
                return None"""
THELD = """            if any((str(c).strip().lower(), str(kk).strip().lower()) == (cat, k) for c, kk, _ in fields):
                return None"""
TCUR = """                if vals[-1] == want:                 # of a list, the value stored last"""
UPD = """            if _twin is not None:
                return (f"Unchanged: {_twin[0]}.{_twin[1]} already holds this address — \""""
STRIPK = """        k = str(key).strip().lower()         # a hand-written "home " is the key `home` (§4WL r2)"""
NOTE1 = """                         "that one is not stored without a recall — and never put them in a web search)")"""
# tools/memory
EARLY = """        if _held is not None and not isinstance(_held, list) and str(_held).strip() == _anchor_temporal(value).strip():"""
EARLYIF = """    _held = None
    if isinstance(value, str) and value != "":"""
TWINT = """        if _twin is not None:
            return (f"NOOP: Profile already has this address, under"""
LISTN = """        if isinstance(value, str) and value.strip() and isinstance(_held, list) \\
                and _anchor_temporal(value).strip() in [x.strip() for x in _held if isinstance(x, str)]:"""
CANON = """        cat, k = _PM.canonicalize(str(category).strip().lower(), str(key).strip().lower())
        sub = data.get(cat)"""
BUSP = """    _prof0 = profile_memory if profile_memory is not None else getattr(memory_bus, "profile", None)"""

WMARK = """    if set(said) & marks and not set(t_full) & marks:"""
WSTRIP = """        if plain(t_name) and plain(said) in (plain(t_name), plain(t_full)):       # a town called "Of" has no such phrase"""
WELSE = """    if not t_name or not suburb:
        return asked, None, asked"""
WHOME = """    if said in (t_name, t_full, s_name, s_name + t_name, s_name + t_full):"""
NUMS = """            if isinstance(lat, bool) or isinstance(lon, bool) or not isinstance(lat, (int, float)) \\
                    or not isinstance(lon, (int, float)):
                continue"""
BOUNDS = """            if not (abs(lat) <= 90 and abs(lon) <= 180):     # also false for nan and inf
                continue"""
HELD = """                if (cat, k) == held:
                    continue"""
REL2 = """            continue                             # somebody else's home is not where the owner is (r3)"""
TPLAIN = """    if hidden:
        return ", ".join(place_names(text)) or None"""
TWOPC = """    if len(re.findall(_HA_POSTCODE, s)) > 1:
        return []"""
ISPL = """    if not isinstance(text, str) or not _HA_PLACE.fullmatch(text):
        return False"""
ALPHA = """    if not all(ch.isalpha() or ch == " " for ch in text):   # numerals of a letter-like class are no letters
        return False"""
NOPL = """    return not any(len(w) < 2 or w in not_a_place for w in words)"""
ALLP = """    return parts if parts and all(is_place_name(p) for p in parts) else []"""
PIECE = """            if not is_place_name(piece):
                return []"""
TADDR = """            if not address_patterns([want]):          # "detached, with a garden" twice is not "this address" (r3)
                return None"""

HINT = """        return hint if _weather_place(hint, data)[:2] == (town, None) else \"\""""
HINTIF = """            hint = _centre_hint(data) if _suburb else \"\""""
TOWNNUM = """                            res = _nearest_match(_rows[:1] if isinstance(_rows, list) else None, None)"""
WORD = """_HA_WORD = r"[^\\W\\d_]+\""""

MUT = [
    ("CONTROL no-op", SY, NOTE, NOTE + "  # no-op"),
    ("CONTROL known-bad", SY, NOTE, "    return report"),
    # the weather tool
    ("W1 member-gets-the-owners-place", SY, MEMBER, "    if profile_memory:"),
    ("W2 log-on-every-call", SY, LOGIF, "            if _suburb or (place and not asked):"),
    ("W3 log-line-without-the-area", SY, LOGLOC, LOGLOC.replace("{label or location}", "{location}")),
    ("W4 suburb-alone-is-no-location", SY, NOLOC, "    if not location:"),
    ("W5 note-on-an-error", SY, NOTEIF, "    if not suburb or not isinstance(report, str):"),
    ("W6 note-without-a-suburb", SY, NOTEIF, '    if not isinstance(report, str) or not report.startswith("REPORT"):'),
    ("W7 home-note-always", SY, NSUB, NSUB.replace('if used == "suburb":', "if True:")),
    ("W8 reading-said-when-nothing-was-named", SY, NASK, NASK.replace("if asked:", "if True:")),
    ("W9 hint-even-when-none-works", SY, NWORD, """            note += f"; for the town itself ask for '{hint}'.\""""),
    ("W10 unasked-blames-the-geocoder", SY, NTOWN, '    elif used in ("town", "unasked"):'),
    ("W11 same-place-gets-a-town-note", SY, NSAME, '    elif used == "never":\n        return report'),
    ("W12 suburb-asked-for-one-result", SY, CNT, CNT.replace("count=10", "count=1")),
    ("W13 refusal-without-tor", SY, SREF, SREF.replace(" and tor", "")),
    ("W14 refusal-is-a-fault", SY, SREF, SREF.replace('"refused"', '"failed"')),
    ("W15 fault-read-as-not-found", SY, S200, S200.replace('"failed"', '"ok"')),
    ("W16 no-match-is-a-fault", SY, SNONE, SNONE.replace('"ok"', '"failed"')),
    ("W17 town-under-another-name-is-a-suburb", SY, SSAME, "        if False:"),
    ("W18 used-starts-as-town", SY, USED0, '    used = "town"       # →'),
    ("W19 suburb-never-asked", SY, PLACE, PLACE.replace("if suburb:", "if False:")),
    ("W20 suburb-always-through-tor-rules", SY, TORARG, TORARG.replace('mode == "TOR"', "True")),
    ("W21 found-suburb-not-marked", SY, FOUND, "                            place = _sub"),
    ("W22 every-miss-is-not-found-near", SY, UMAP, '                            used = "town"'),
    ("W23 suburb-alone-unknown-not-reported", SY, ALONE_OK, ALONE_OK.replace("geo_not_found = True", "geo_not_found = False")),
    ("W24 suburb-alone-not-retried", SY, ALONE_ROT, ALONE_ROT.replace("                            continue", "                            break")),
    ("W25 by-name-match-called-the-home-area", SY, WTTR, '        location, used = suburb, "suburb"'),
    # the profile's town and the suburb
    ("T1 location-with-digits-as-written", SY, TDIG, "    if False:\n        pass"),
    ("T2 list-first-value", SY, TLAST, TLAST.replace("reversed(value)", "value")),
    ("T3 first-candidate-ends-the-search", SY, P1, "        if _text(loc):\n            return _town_only(loc)"),
    ("T4 hidden-keys-read-as-written", SY, P2, P2.replace('hidden=kl in ("residence", "home")', "hidden=False")),
    ("T5 town-words-are-a-suburb", SY, SUBTOWN, "    if False:"),
    ("T6 town-name-inside-is-a-suburb", SY, SUBTOWN, "    if sub_w <= set(_words(town)):"),
    ("T7 last-place-is-the-suburb", SY, SUB0, "        return None\n    return parts[-1]"),
    ("T8 town-before-suburb", SY, AREA, '    return ", ".join(x for x in (town, suburb) if x)'),
    ("T9 area-repeats-the-suburb", SY, AREAREST, AREAREST.replace("[1:]", "[0:]")),
    ("T10 town-before-home-area", SY, FIND, "    loc = _profile_town(data) or _home_area(data)"),
    ("T11 somebody-elses-address", SY, REL, '            if False:\n                continue'),
    ("T12 any-key-with-address-in-it", SY, AKEY, """                if re.search(r"address","""),
    ("T13 address-fallback-as-written", SY, AFALL, AFALL.replace("hidden=True", "hidden=False")),
    ("T14 on-file-line-always", SY, ONFILE, "            if True:"),
    # which place a call means
    ("C1 no-place-means-the-town", SY, WNOASK, WNOASK.replace("if suburb:", "if False:")),
    ("C2 digits-read-as-home", SY, WDIG, "    if not town:"),
    ("C10 kentro-unknown", SY, CMARK, CMARK.replace(', "kentro"', "")),
    ("C11 anchor-repeats-the-suburb", SY, ANCHOR, ANCHOR.replace("[1:]", "[0:]")),
    # the nearest match
    ("N1 limit-60", SY, MAXKM, "SUBURB_MAX_KM = 60.0"),
    ("N2 limit-90", SY, MAXKM, "SUBURB_MAX_KM = 90.0"),
    ("N3 miles", SY, KM, KM.replace("6371.0", "3959.0")),
    ("N6 no-anchor-no-match", SY, NOANCH, "            if anchor is None:\n                continue"),
    ("N7 any-distance", SY, NEAR, "        if True:"),
    ("N8 farthest", SY, MIN, "    return max(good)[2] if good else None"),
    # the address parser
    ("E1 four-digit-house-number", EG, HOUSE, HOUSE.replace("{1,3}", "{1,4}")),
    ("E2 greek-postcode-unknown", EG, PCODE, PCODE.replace(r"|\d{3} \d{2}", "")),
    ("E3 postcode-inside-a-word", EG, PCODE, PCODE.replace(r"(?<![\w])", "")),
    ("E4 five-word-place", EG, PLACERX, PLACERX.replace("{{0,3}}", "{{0,4}}")),
    ("E5 non-string-stringified", EG, NOSTR, '    return ""'),
    ("E6 no-normalisation", EG, NFKC, 'value if unicodedata.category(ch) != "Cf")'),
    ("E7 zero-width-kept", EG, NFKC, 'unicodedata.normalize("NFKC", value))'),
    ("E12 number-first-keeps-the-street", EG, NUMFIRST, NUMFIRST.replace("chunks = parts[1:]", "chunks = parts")),
    ("E13 tail-dropped", EG, TAIL, "        chunks = parts[1:]"),
    ("E14 unit-first-read", EG, STREETSTOP, "    if all(w in street_words for w in street):\n        return []"),
    ("E15 street-word-alone-is-a-street", EG, STREETSTOP, "    if any(w in not_a_place - street_words for w in street):\n        return []"),
    ("C3 centre-word-inside-the-town-name", SY, WMARK, "    if set(said) & marks:"),
    ("C4 any-centre-word-is-the-town", SY, WSTRIP, "        if True:"),
    ("C5 centre-phrase-without-a-home-area", SY, WELSE, "    if not t_name:\n        return asked, None, asked"),
    ("C6 any-order-names-home", SY, WHOME, "    if sorted(said) in [sorted(x) for x in (t_name, t_full, s_name, s_name + t_name, s_name + t_full)]:"),
    ("C7 the-and-of-kept-in-the-town", SY, "plain(said) in (plain(t_name), plain(t_full)):", "plain(said) in (t_name, t_full):"),
    ("C8 suburb-alone-not-home", SY, WHOME, WHOME.replace("t_full, s_name, s_name + t_name", "t_full, s_name + t_name")),
    ("C9 full-town-not-home", SY, WHOME, WHOME.replace("(t_name, t_full, s_name,", "(t_name, s_name,")),
    ("N4 text-coordinates-accepted", SY, NUMS, "            if isinstance(lat, bool) or isinstance(lon, bool):\n                continue\n            lat, lon = float(lat), float(lon)"),
    ("N5 bool-accepted", SY, NUMS, "            if not isinstance(lat, (int, float)) \\\n                    or not isinstance(lon, (int, float)):\n                continue"),
    ("N9 out-of-range-accepted", SY, BOUNDS, "            if lat != lat or lon != lon:\n                continue"),
    ("T15 home-address-read-as-the-town", SY, HELD, "                if False:\n                    continue"),
    ("T16 somebody-elses-home", SY, REL2, "            pass"),
    ("T17 hidden-digit-free-as-written", SY, TPLAIN, "    if False:\n        return None"),
    ("T18 town-read-strictly", SY, TPLAIN, TPLAIN.replace("if hidden:", "if True:")),
    ("E9 two-postcodes-read", EG, TWOPC, "    if False:\n        return []"),
    ("E10 place-shape-unchecked", EG, ISPL, "    if not isinstance(text, str):\n        return False"),
    ("E18 one-letter-word-is-a-place", EG, NOPL, "    return not any(w in not_a_place for w in words)"),
    ("E19 stop-list-off", EG, NOPL, "    return not any(len(w) < 2 for w in words)"),
    ("E20 any-part-a-place-is-enough", EG, ALLP, ALLP.replace("all(", "any(")),
    ("E21 piece-unchecked", EG, PIECE, "            if False:\n                return []"),
    ("P15 twin-for-any-text", PR, TADDR, "            if False:\n                return None"),
    ("C12 hint-unchecked", SY, HINT, "        return hint"),
    ("C13 no-hint", SY, HINTIF, '            hint = ""'),
    ("N10 town-coordinates-unchecked", SY, TOWNNUM, '                            res = _rows[0]'),
    ("N11 non-list-raises", SY, TOWNNUM, "                            res = _nearest_match(_rows[:1], None)"),
    ("N12 broken-answer-unnamed", SY, """                                last_error = "the geocoder's answer had no usable coordinates\"""", "                                pass"),
    ("C14 empty-town-name-matches", SY, """        if plain(t_name) and plain(said) in""", "        if plain(said) in"),
    ("E11 non-letters-in-a-place", EG, ALPHA, "    if False:\n        return False"),
    ("E16 punctuation-inside-a-word", EG, WORD, """_HA_WORD = r"[^\\W\\d_](?:[^\\W\\d_]|['.\\-])*\""""),
    # the profile
    ("P1 address-prefix-keys", PR, KEYRX, KEYRX.replace("address$|", "address|")),
    ("P2 lives-at-unknown", PR, KEYRX2, KEYRX2.replace("|lives_?at", "")),
    ("P3 any-category", PR, OWNERCAT, "            if not isinstance(sub, dict):\n                continue"),
    ("P4 padding-kept", PR, VALS, VALS.replace("[x.strip() for x in", "[x for x in")),
    ("P5 non-strings-stringified", PR, VALS, "                vals = [str(x).strip() for x in (v if isinstance(v, list) else [v]) if str(x).strip()]"),
    ("P6 first-of-a-list", PR, HLAST, HLAST.replace("reversed(vals)", "vals")),
    ("P7 root-before-address", PR, HSORT, HSORT.replace('(str(k).strip().lower() != "address", str(cat).strip().lower() != "root")', '(str(cat).strip().lower() != "root", str(k).strip().lower() != "address")')),
    ("P8 twin-for-any-key", PR, TWANT, "            if not want or cat not in _OWNER_CATEGORIES:\n                return None"),
    ("P9 twin-for-any-category", PR, TWANT, "            if not want or not self._HOME_ADDRESS_KEY.search(k):\n                return None"),
    ("P10 twin-swallows-a-held-field", PR, THELD, "            if False:\n                return None"),
    ("P11 twin-any-list-item", PR, TCUR, "                if want in vals:"),
    ("P12 update-writes-the-duplicate", PR, UPD, UPD.replace("if _twin is not None:", "if False:")),
    ("P13 padded-key-shown", PR, STRIPK, "        k = str(key).lower()"),
    ("P14 note-without-the-rule", PR, NOTE1, '                         "to guess — and never put them in a web search)")'),
    # update_profile
    ("M1 early-noop-off", ME, EARLY, "        if False:"),
    ("M2 early-noop-by-prefix", ME, EARLY, EARLY.replace("str(_held).strip() == _anchor_temporal(value).strip()", "str(_held).strip().startswith(_anchor_temporal(value).strip())")),
    ("M3 early-noop-any-case", ME, EARLY, EARLY.replace("str(_held).strip() == _anchor_temporal(value).strip()", "str(_held).strip().lower() == _anchor_temporal(value).strip().lower()")),
    ("M4 early-noop-unanchored", ME, EARLY, EARLY.replace("_anchor_temporal(value).strip()", "value.strip()")),
    ("M5 early-noop-for-a-list-repr", ME, EARLY, EARLY.replace(" and not isinstance(_held, list)", "")),
    ("M6 nothing-held-equals-None", ME, EARLY, EARLY.replace("_held is not None and ", "")),
    ("M7 delete-answered-already-stored", ME, EARLYIF, "    _held = None\n    if isinstance(value, str):"),
    ("M8 twin-noop-off", ME, TWINT, TWINT.replace("if _twin is not None:", "if False:")),
    ("M9 list-noop-off", ME, LISTN, "        if False:"),
    ("M10 list-noop-for-any-value", ME, LISTN, "        if isinstance(value, str) and value.strip() and isinstance(_held, list):"),
    ("M11 lookup-not-canonical", ME, CANON, "        cat, k = str(category).strip().lower(), str(key).strip().lower()\n        sub = data.get(cat)"),
    ("M12 bus-profile-ignored", ME, BUSP, "    _prof0 = profile_memory"),
]
FORCE: dict = {}
ONLY: dict = {}
PINS = ["tests/test_4wl_home_area.py", "tests/test_open_audit_fixes.py"]


def main():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    args = sys.argv[1:] or ["all"]
    workers = 6
    if args[0].startswith("-j"):
        workers = int(args[0][2:]); args = args[1:] or ["all"]
    if args[0] == "rerun":
        want = set(args[1:]); batch = [m for m in MUT if m[0].split(" ")[0] in want or m[0].startswith("CONTROL")]
    else:
        batch = MUT
    srcs = sorted({m[1] for m in MUT})
    originals = {f: open(os.path.join(ROOT, f)).read() for f in srcs}
    bad = [lab for lab, f, old, new in MUT if originals[f].count(old) != 1 or old == new]
    if bad:
        raise SystemExit(f"anchors not unique/absent: {bad}")
    if len({m[0] for m in MUT}) != len(MUT) or any(lab not in {m[0] for m in MUT} for lab in list(FORCE) + list(ONLY)):
        raise SystemExit("duplicate mutant label, or a FORCE entry names no mutant")
    missing = [p for p in PINS if not os.path.exists(os.path.join(ROOT, p))]
    if missing:
        raise SystemExit(f"test files not found: {missing}")
    if args[0] == "check":
        print(f"anchors ok: {len(MUT)} mutants in {len(srcs)} files; {len(PINS)} test files"); return
    import battery_cov as BC
    cov = BC.build_map(srcs, PINS, log=lambda m: print(m, flush=True))
    sel = {lab: BC.tests_for(cov, f, old, originals[f]) for lab, f, old, new in batch}
    union = sorted({i for v in sel.values() if v for i in v})

    def select(label, f, old):
        if label.startswith("CONTROL no-op"):
            return union, f"cov {len(union)} tests (all covering)"
        if label in ONLY:
            return list(ONLY[label]), f"only {len(ONLY[label])} file(s)"
        ids = sel.get(label)
        if label in FORCE:
            ids = sorted(set(ids or []) | set(FORCE[label]))
        if ids:
            return ids, f"cov {len(ids)} tests"
        return list(PINS), f"fallback {len(PINS)} files"
    print(f"{len(PINS)} test files; {len(batch)} mutants; {len(union)} covering tests; {workers} trees", flush=True)
    res = BC.run_parallel(batch, originals, select, workers=workers, log=lambda m: print(m, flush=True))
    by = {}
    for _, st, _, _ in res:
        by[st] = by.get(st, 0) + 1
    print("SUMMARY " + " ".join(f"{k.lower()}={v}" for k, v in sorted(by.items())), flush=True)
    for lab, st, tier, tail in res:
        if st != "KILLED":
            print(f"  {st:8} {lab} — [{tier}] {tail}", flush=True)


if __name__ == "__main__":
    main()
