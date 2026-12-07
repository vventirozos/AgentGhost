#!/usr/bin/env python3
r"""§4WM battery — the memory review fixes (2026-12-06): the stores (profile write-protection, add-only,
amount revisions, store sizes, other-writer refusal, mirror union and sweep, forget traces, restore, the
live repair), the read side (hidden fields by name, hidden values in any text, fact history, expand,
health predicates) and the extractor (material cut, short answers, digit gates, owner node, hidden
values in logs, journal re-queues). A no-op control must SURVIVE, a known-bad control must DIE.
      python3 scripts/mutate_4wm.py [-jN] [all|rerun K1 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PR = "src/ghost_agent/memory/profile.py"
SW = "src/ghost_agent/memory/store_watch.py"
SL = "src/ghost_agent/memory/store_lock.py"
GR = "src/ghost_agent/memory/graph.py"
VE = "src/ghost_agent/memory/vector.py"
FL = "src/ghost_agent/memory/fact_ledger.py"
SN = "src/ghost_agent/memory/snapshot.py"
DR = "src/ghost_agent/core/dream.py"
ME = "src/ghost_agent/tools/memory.py"
RP = "scripts/repair_4wm_live.py"
RR = "src/ghost_agent/memory/recall_rules.py"
BU = "src/ghost_agent/core/bus.py"
EG = "src/ghost_agent/memory/egress.py"
AT = "src/ghost_agent/memory/attribution.py"
AG = "src/ghost_agent/core/agent.py"
JR = "src/ghost_agent/memory/journal.py"

# ── anchors used by more than one mutant ─────────────────────────────────────
HELD0 = """        if not self.file_path.exists() and self._held_fields() == 0:"""
ADDOW = """            if self._degraded or self._other_writer():
                return AddOnlyResult(_DEGRADED_MSG)"""
NREV = """    return ma == mb and len(re.findall(r"[^\\W\\d_]{3,}", ma)) >= 2"""
REVISES = """        return bool(a and b and a[0] == b[0] and len(a[0]) >= 3)"""
ALARM = """ALARM_FROM = 5"""
HCO = """    out = history_current_only(got, idx)"""
EXPALL = """        if all(h in opened or (h == "@address" and addr_open) for h in hits):"""
ADDRN = """    return (rs <= _ADDR_NAMED_NOUNS and bool(rs & _ADDR_NAMED_CORE)
            and (has_owner or bool(wset & _NAMED_ON_FILE)))"""
DESCP = """        return bool(rs & person) and rs <= (_DESC_NAMED | person)"""
HHLEN = """        hits = {ident for ident, v in self._hidden if len(v) >= 6 and v in f}"""
HPRED = """    return pu in HEALTH_PREDICATES or bool(_HEALTH_PRED_RE.match(pu))"""
HWORD = """        if len(w) < 5 or w in _HEALTH_COMMON_WORDS or w in _HEALTH_NON_VALUES:"""
QNOW = """    return not re.search(r"\\b(?:would|did|before|used|want\\w*|wish\\w*|should|could|like\\s+to|some\\s?day|love\\s+to|\""""
DIGITS = """    return all(re.search(r"(?<!\\d)" + d + r"(?!\\d)", t) for d in _digit_runs(value))"""
REQ = """    return bool(_REQUEST_FACT.search(t)) and not _DURABLE_CUE.search(t)"""
CTRL = '_CONTROL_CHARS = re.compile("[\\x00-\\x08\\x0b-\\x1f\\x7f-\\x9f\\u202a-\\u202e\\u2066-\\u2069\\ud800-\\udfff]")'
AGE = """            if key == "age" or key.endswith("_age"):"""
CONFL = """        if any(o not in kept and profile_memory.is_on_demand(cat, k, value=o) is not True for o in live):"""
HDESC = """                            if hit >= 2 and hit * 2 >= len(dw):"""
RMARK = """        return any(_rel(o, new_value) not in ("same", "new_richer") for o in olds)"""
GATE = """                if retries < _JRL_GATE:"""
OWNALIAS = """        if isinstance(v, str) and " ".join(v.lower().split()) in (_OWNER_NODE_ALIASES - {"user"}):"""
RPKEYW = """    if not words or not words <= OWNER_KEY_WORDS:"""
STATESV = """            if not words or not words <= have:"""

MUT = [
    ("CONTROL no-op", PR, NREV, NREV + "  # no-op"),
    ("CONTROL known-bad", PR, ADDOW, "            if False:\n                return AddOnlyResult(_DEGRADED_MSG)"),
    # ── stores: the profile's write-protection ──────────────────────────────
    ("S1 missing-file-reseeded", PR, HELD0, "        if not self.file_path.exists():"),
    ("S2 missing-file-writable", PR, """                if self._held_fields() > 0:""", "                if False:"),
    ("S3 held-fields-never-known", PR, """            return known(self.file_path.parent, "profile")""", "            return 0"),
    ("S4 corrupt-profile-writable", PR, """                self._degraded = True
                if not getattr(self, "_corrupt_noted", False):""",
     """                self._degraded = False
                if not getattr(self, "_corrupt_noted", False):"""),
    ("S5 corrupt-copy-per-run", PR, """                        _same = next((o for o in self.file_path.parent.glob("user_profile.corrupt-*.json")""",
     """                        _same = None and next((o for o in self.file_path.parent.glob("user_profile.corrupt-*.json")"""),
    ("S6 corrupt-file-moved-aside", PR, """                            shutil.copy2(self.file_path, sidecar)""",
     """                            shutil.move(self.file_path, sidecar)"""),
    ("S7 other-writer-never-seen", PR, """        return bool(who)""", "        return False"),
    ("S8 update-beside-another-writer", PR, """            if self._degraded or self._other_writer():
                # fresh review (§4KW)""", """            if self._degraded:
                # fresh review (§4KW)"""),
    ("S9 add-only-beside-another-writer", PR, ADDOW, "            if self._degraded:\n                return AddOnlyResult(_DEGRADED_MSG)"),
    ("S10 investments-note-gone", PR, """                if key == "investments":""", "                if False:"),
    # ── stores: amounts revised ─────────────────────────────────────────────
    ("N1 any-text-change-is-a-revision", PR, """    if a == b or not (_DIGITS_RE.search(a) and _DIGITS_RE.search(b)):""", "    if a == b:"),
    ("N2 any-number-is-an-amount", PR, """    if any(len(_AMOUNT_RE.findall(x)) != len(_DIGITS_RE.findall(x)) for x in (a, b)):""", "    if False:"),
    ("N3 one-word-is-enough", PR, NREV, NREV.replace(">= 2", ">= 1")),
    ("N4 percent-not-an-amount", PR, """\\d+(?:[.,]\\d+)*\\s*(?:%|€|""", """\\d+(?:[.,]\\d+)*\\s*(?:€|"""),
    ("N5 euros-word-not-an-amount", PR, """(?:euros?|eur|usd|dollars?|gbp|pounds?)\\b))\"""", """(?:eur|usd|dollars?|gbp|pounds?)\\b))\""""),
    ("N6 same-fact-ignores-amounts", PR, """        return _number_revision(a, b)

    @classmethod""", """        return False

    @classmethod"""),
    ("N7 list-exact-hit-off", PR, """                hit = next((i for i, it in enumerate(items) if it.lower() == v.strip().lower()), None)""",
     "                hit = None"),
    ("N8 list-amount-replaced", PR, """if self._same_fact(it, v) and not _number_revision(it, v)), None)""", """if self._same_fact(it, v)), None)"""),
    ("N9 revision-not-recorded", PR, """                    if _number_revision(existing_str, v):    # §4WM r1""", "                    if False:"),
    # ── stores: add_only ────────────────────────────────────────────────────
    ("A1 field-names-any-type", PR, """        if not (isinstance(category, str) and category.strip() and isinstance(key, str) and key.strip()):""",
     "        if not (category and key):"),
    ("A2 nan-stored", PR, """                    and not (isinstance(x, float) and x != x or x in (float("inf"), float("-inf"))))""",
     """                    and not (isinstance(x, float) and x != x))"""),
    ("A2b inf-stored", PR, """                    and not (isinstance(x, float) and x != x or x in (float("inf"), float("-inf"))))""",
     """                    and not (x in (float("inf"), float("-inf"))))"""),
    ("A2c bool-stored", PR, """            return (not isinstance(x, (bool, bytes, bytearray)) and isinstance(x, (str, int, float))""",
     """            return (isinstance(x, (str, int, float))"""),
    ("A24 singleton-plural-appends", PR, """            plural = plural_key(k) and k not in _SINGLETON_KEYS""", """            plural = plural_key(k)"""),
    ("AD1 graph-additive-deletes", GR, """        removed = 0 if additive else sum(""", """        removed = sum("""),
    ("AD2 vector-additive-deletes", VE, """        if additive:
            stale = []          # §4WM r4""", """        if False:
            stale = []          # §4WM r4"""),
    ("AD3 sync-not-forwarded", ME, """                    _kw["additive"] = True""", """                    pass"""),
    ("AD4 store-without-switch-synced", ME, """                    if "additive" not in _params:
                        continue""", """                    if False:
                        continue"""),
    ("AD5 hidden-field-mirror-kept", ME, """            # extractor's additive sync removes them (a same-turn street edge stayed)
            additive = False""", """            # extractor's additive sync removes them (a same-turn street edge stayed)
            pass"""),
    ("AD6 additive-retires-legacy", ME, """            _kw = dict(category=cat, retire_legacy=_retire and not additive, legacy_values=_prev)""",
     """            _kw = dict(category=cat, retire_legacy=_retire, legacy_values=_prev)"""),
    ("A3 limit-51", PR, """_ADD_ONLY_MAX_ITEMS = 50""", "_ADD_ONLY_MAX_ITEMS = 51"),
    ("A4 over-limit-unreported", PR, """            refused.extend(over)""", "            pass"),
    ("A5 repeats-counted-against-limit", PR, """        items = list(dict.fromkeys(items))
        over =""", """        items = list(items)
        over ="""),
    ("A6 same-call-revision-written", PR, """                    if any(_same(x, n) or _revises(x, n) for x in kept):""",
     """                    if any(_same(x, n) for x in kept):"""),
    ("A7 several-values-one-field", PR, """                if len(kept) > 1 and not plural:""", "                if False:"),
    ("A8 empty-field-no-cap", PR, """                    if len(written) >= cap:""", "                    if False:"),
    ("A9 plural-kept-scalar", PR, """                    if _h is not None and not isinstance(_h, list):""", "                    if False:"),
    ("A10 restatement-in-other-words-refused", PR, """                    if _same(stored_v, n):""", "                    if stored_v == n:"),
    ("A11 scalar-under-plural-refused", PR, """            elif not isinstance(held, list) and not plural:""", "            elif not isinstance(held, list):"),
    ("A12 list-under-one-value-key-appended", PR, """                    elif not plural:
                        refused.append((n, "the field holds a list under a one-value key"))""",
     """                    elif False:
                        refused.append((n, "the field holds a list under a one-value key"))"""),
    ("A13 revision-of-a-stored-item-appended", PR, """                    elif any(_revises(s, n) for s in stored + written):""", "                    elif False:"),
    ("A14 revision-within-call-appended", PR, """                    elif any(_revises(s, n) for s in stored + written):""",
     "                    elif any(_revises(s, n) for s in stored):"),
    ("A15 list-cap-evicts", PR, """                    elif count >= cap:""", "                    elif False:"),
    ("A16 count-not-advanced", PR, """                            written.append(n)
                            count += 1""", """                            written.append(n)
                            count += 0"""),
    ("A17 first-word-revision-off", PR, REVISES, "        return False"),
    ("A18 short-first-word-revises", PR, REVISES, REVISES.replace(">= 3", ">= 1")),
    ("A19 stored-richer-not-same", PR, """                    or same_fact_relation(stored_v, n) in ("same", "stored_richer"))""",
     """                    or same_fact_relation(stored_v, n) in ("same",))"""),
    ("A20 new-richer-not-a-revision", PR, """        if self._same_fact(stored_v, n) or same_fact_relation(stored_v, n) == "new_richer":""",
     """        if self._same_fact(stored_v, n):"""),
    ("A21 unchanged-beside-refusals", PR, """                status = "unchanged" if unchanged and not refused else \"\"""",
     """                status = "unchanged" if unchanged else \"\""""),
    ("A22 refusals-unlogged", PR, """            self._log_refusals(cat, k, refused)
            return AddOnlyResult(status or "unchanged\"""", """            return AddOnlyResult(status or "unchanged\""""),
    ("A23 conflict-logged-with-the-date", PR, """            "the value disagrees with the stored birth date" if str(w).startswith("Error: CONFLICT")""",
     """            "the value disagrees with the stored birth date" if False"""),
    # ── stores: sizes ────────────────────────────────────────────────────────
    ("W1 alarm-from-1", SW, ALARM, "ALARM_FROM = 1"),
    ("W2 alarm-from-6", SW, ALARM, "ALARM_FROM = 6"),
    ("W3 known-any-size", SW, """    return n if n >= ALARM_FROM else 0""", "    return n"),
    ("W4 emptied-any-size", SW, """        if was >= ALARM_FROM and int(n) <= 0:""", "        if int(n) <= 0:"),
    ("W5 alarm-overwrites-record", SW, """            if int(n) <= 0 and _count(seen.get(name)) >= ALARM_FROM:""", "            if False:"),
    ("W6 alarm-not-flagged", SW, """                    seen[name]["alarm"] = now""", "                    pass"),
    ("W7 healthy-store-accepted", SW, """    if not alarmed:
        return False
    seen.pop(name, None)""", """    if False:
        return False
    seen.pop(name, None)"""),
    ("W8 missing-profile-not-acceptable", SW, """    if not alarmed and name == "profile":""", "    if False:"),
    ("W9 vector-unwatched", SW, """        out["vector"] = _try(col.count)""", "        pass"),
    ("W10 skeleton-counted", SW, """        out["profile"] = None if n is None else (0 if n <= 1 else n)""",
     """        out["profile"] = None if n is None else n"""),
    # ── stores: one writer ───────────────────────────────────────────────────
    ("L1 own-lock-is-another-writer", SL, """        if str(d) in _HELD:
            return None""", """        if False:
            return None"""),
    ("L2 held-lock-not-reported", SL, """    except BlockingIOError:
        return _holder(path)""", """    except BlockingIOError:
        return None"""),
    ("G1 graph-beside-another-writer", GR, """        if _who:
            logger.warning("graph write refused""", """        if False:
            logger.warning("graph write refused"""),
    ("G2 add-only-supersedes", GR, """                        if conflicting and not supersede:""", "                        if False:"),
    ("G3 prune-ignores-kept", GR, """                    if _keep:
                        rows =""", """                    if False:
                        rows ="""),
    ("G4 prune-keeps-anyones-predicate", GR, """                        rows = [r for r in rows if not (str(r[0] or "").strip().lower() == "user"
                                                        and str(r[1] or "").upper() in _keep)]""",
     """                        rows = [r for r in rows if not (str(r[1] or "").upper() in _keep)]"""),
    ("V1 near-unkeyed-replaces", VE, """                    if (dist < 0.05 and not keys_conflict) or (dist < 0.50 and keys_agree):""",
     """                    if (dist < 0.20 and not keys_conflict) or (dist < 0.50 and keys_agree):"""),
    ("V2 keys-need-not-agree", VE, """                    keys_agree = new_key is not None and neighbor_key is not None and not keys_conflict""",
     """                    keys_agree = not keys_conflict"""),
    ("V3 manual-rows-evicted", VE, """            key=lambda im: (str((im[1] or {}).get("type", "")) == "manual",""",
     """            key=lambda im: (False,"""),
    # ── stores: fact history / restore / prune ──────────────────────────────
    ("F1 kept-fact-history-deleted", FL, """                        and not (keep is not None and keep(r))]
                if gone and not dry:""", """                        ]
                if gone and not dry:"""),
    ("F2 dry-run-deletes", FL, """                if gone and not dry:""", "                if gone:"),
    ("F3 quote-kept", FL, """                    c.executemany("UPDATE ledger SET said = '' WHERE id = ?", [(i,) for i in quoted])""",
     "                    pass"),
    ("F4 quote-blanked-on-kept-fact", FL, """                              and not (keep is not None and keep(r))]""", "                              ]"),
    ("F5 previous-value-ignored", FL, """for f in ("value", "prev_value"))""", """for f in ("value",))"""),
    ("R1 wrong-home-restored", SN, """    if not (home / "system").is_dir():""", "    if False:"),
    ("R2 non-object-profile-restored", SN, """            if not isinstance(_prof, dict):
                raise ValueError("not an object")""", """            if False:
                raise ValueError("not an object")"""),
    ("R3 restore-beside-a-holder", SN, """            acquire_writer_lock(live, "restore")""", "            pass"),
    ("R4 unverified-snapshot-restored", SN, """    if problems:
        out["problems"] = [f"the snapshot does not verify""", """    if False:
        out["problems"] = [f"the snapshot does not verify"""),
    ("D1 dream-prunes-mirrors", DR, """                _gpruned = await asyncio.to_thread(_graph.prune_stale_edges, keep_predicates=_keep)""",
     """                _gpruned = await asyncio.to_thread(_graph.prune_stale_edges)"""),
    # ── stores: tools/memory.py mirrors, sweep, forget ──────────────────────
    ("M1 degraded-profile-names-predicates", ME, """        if profile_memory is None or getattr(profile_memory, "_degraded", False) is True:
            return set()
        data = profile_memory.load() or {}""", """        if profile_memory is None:
            return set()
        data = profile_memory.load() or {}"""),
    ("M2 no-mirror-union", ME, """                if (str(_c), str(_f)) == (cat, k) or _mn(_c, _f).replace(" ", "_") != _mine.replace(" ", "_"):""",
     "                if True:"),
    ("M3 union-takes-hidden-field", ME, """                if profile_memory.is_on_demand(_c, _f) is True:
                    continue
                for _v in (_held""", """                if False:
                    continue
                for _v in (_held"""),
    ("M4 union-takes-hidden-value", ME, """                            or profile_memory.is_on_demand(_c, _f, value=_v) is True:""",
     "                            or False:"),
    ("M5 vector-union-by-graph-name", ME, """                    if _mn(_c, _f) == _mine and _v not in _vector_values:""",
     """                    if _v not in _vector_values:"""),
    ("M6 sweep-each-time", ME, """            if rid in done:
                continue""", """            if False:
                continue"""),
    ("M7 sweep-present-field", ME, """            if cat and k and (cat, k) not in held:""", "            if cat and k:"),
    ("M8 broken-marker-resweeps", ME, """        if broken:
            pretty_log("Mirror Sweep\"""", """        if False:
            pretty_log("Mirror Sweep\""""),
    ("M9 string-swept-list-read", ME, """                if not isinstance(got, dict) or not isinstance(got.get("swept", []), list) \\""",
     """                if not isinstance(got, dict) \\"""),
    ("M10 synced-store-resynced", ME, """        todo = {n: st for n, st in _stores.items() if st is not None and n not in done_st}""",
     """        todo = {n: st for n, st in _stores.items() if st is not None}"""),
    ("M11 lag-marked-swept", ME, """        if all(n in ok for n, st in _stores.items() if st is not None):""", "        if True:"),
    ("M12 sweep-never-marked", ME, """    if _swept or _partial:""", "    if False:"),
    ("M13 blind-vector-forget", ME, """        if _vblind and _names_an_entity(clean_target):""", "        if False:"),
    ("M14 owner-name-vector-forget", ME, """        elif _names_an_entity(clean_target) and _is_owner_name(profile_memory, clean_target):""",
     "        elif False:"),
    ("M15 traces-sweep-owner-name", ME, """        if len(ent) < 3 or not _names_an_entity(str(clean_target)) or _is_owner_name(profile_memory, ent):""",
     """        if len(ent) < 3 or not _names_an_entity(str(clean_target)):"""),
    ("M16 traces-blind", ME, """        if profile_memory is not None and getattr(profile_memory, "_degraded", False) is True:
            return out""", """        if False:
            return out"""),
    ("M17 traces-always-removed", ME, """        removed_something = any(str(line).startswith("✅") for line in report)""",
     "        removed_something = True"),
    ("M18 kept-field-history-swept", ME, """                return isinstance(sub, dict) and _names(sub.get(str(row.get("key") or "")))""",
     "                return False"),
    ("M19 graph-row-history-swept", ME, """            return any(_names(v) for sub in _now.values() if isinstance(sub, dict) for v in sub.values())""",
     "            return False"),
    ("M20 documents-unnamed", ME, """            if names:
                listed""", """            if False:
                listed"""),
    ("M21 backups-unnamed", ME, """        if removed_something:
            out.append("ℹ️ Backups""", """        if False:
            out.append("ℹ️ Backups"""),
    ("M22 hidden-never-hidden", ME, """    if not hidden:
        return False
    rid = _current_rid()""", """    if True:
        return False
    rid = _current_rid()"""),
    ("M23 address-key-not-hidden", ME, """            or bool(_PM._HOME_ADDRESS_KEY.search(k))""", "            or False"),
    ("M24 recall-never-opens", ME, """    return not (f"{cat}.{k}" in {str(o).lower() for o in opened} or addr_open)""", "    return True"),
    ("M25 early-noop-always", ME, """    _early = not _hidden_unopened(_prof0, category, key)""", "    _early = True"),
    ("M26 delete-marks-nothing", ME, """            if old_val is not None:
                # §4WM r1 (D5)""", """            if False:
                # §4WM r1 (D5)"""),
    ("M27 bus-replacement-marks-nothing", ME, """        if _marks(_was_note, _pleg0, new_value=value):""", "        if False:"),
    ("M28 legacy-replacement-marks-nothing", ME, """    if _marks(_was_note, msg, new_value=value):""", "    if False:"),
    ("M29 stored-spelling-renamed", ME, """        if isinstance(sub, dict) and raw in sub and norm not in sub:""", "        if False:"),
    ("M30 key-not-normalised", ME, """    key = _normalised_profile_key(profile_memory""", """    key = key if True else _normalised_profile_key(profile_memory"""),
    # ── repair script ───────────────────────────────────────────────────────
    ("P1 another-persons-field-folded", RP, """    if field_subject(cat, key):
        return None""", """    if False:
        return None"""),
    ("P2 capitalised-folded", RP, """    if cat != c or key != str(key or "").strip().lower():""", "    if False:"),
    ("P3 list-into-root", RP, """    if isinstance(value, dict) or (isinstance(value, list) and c not in OWNER_INVEST_CATEGORIES):""",
     "    if isinstance(value, dict):"),
    ("P4 any-category-folded", RP, """    if c not in OWNER_ROOT_CATEGORIES:
        return None""", """    if False:
        return None"""),
    ("P5 any-key-word-folded", RP, RPKEYW, "    if not words:"),
    ("P6 any-root-target", RP, """    if tc != "root" or tk not in ROOT_TARGETS:""", """    if tc != "root":"""),
    ("P7 contact-not-owner", RP, """"residence", "home", "contact", "contacts",""", """"residence", "home", "contacts","""),
    ("P8 phone-not-a-target", RP, """ROOT_TARGETS = frozenset({"location", "address", "phone", "email", "country"})""",
     """ROOT_TARGETS = frozenset({"location", "address", "email", "country"})"""),
    ("P9 empty-target-not-filled", RP, """    if held is None or unwrap(held) in ("", [], None):""", "    if held is None:"),
    ("P10 list-any-overlap-dropped", RP, """        return "drop_same" if vs <= hs else "leave\"""", """        return "drop_same\""""),
    ("P11 richer-value-dropped", RP, """    return {"same": "drop_same", "stored_richer": "drop_poorer"}.get(rel, "leave")""",
     """    return {"same": "drop_same", "stored_richer": "drop_poorer", "new_richer": "drop_poorer"}.get(rel, "leave")"""),
    ("P12 plan-not-redecided", RP, """        action = _decide(raw, cat, k, tc, tk, v)""", "        action = _planned"),
    ("P13 move-loses-date", RP, """            raw.setdefault(tc, {})[tk] = copy.deepcopy(v)""",
     """            raw.setdefault(tc, {})[tk] = __import__("ghost_agent.memory.profile", fromlist=["unwrap"]).unwrap(v)"""),
    ("P14 leave-deletes", RP, """        if action == "leave":""", "        if False:"),
    ("P15 street-alone-is-a-copy", RP, """    return [re.compile(rf"(?<!\\w){st}\\W{{0,3}}{re.escape(num)}(?!\\w)"),""",
     """    return [re.compile(rf"(?<!\\w){st}(?!\\w)"),"""),
    # ── recall: hidden fields by name ───────────────────────────────────────
    ("H1 owner-alone-opens-the-address", RR, """        return has_owner and bool(wset & _NAMED_LIVE)""", "        return has_owner"),
    ("H2 city-alone-opens-the-address", RR, ADDRN, ADDRN.replace("bool(rs & _ADDR_NAMED_CORE)", "True")),
    ("H3 nobodys-address-opens", RR, ADDRN, ADDRN.replace("(has_owner or bool(wset & _NAMED_ON_FILE))", "True")),
    ("H4 on-file-does-not-open", RR, ADDRN, ADDRN.replace("(has_owner or bool(wset & _NAMED_ON_FILE))", "(has_owner)")),
    ("H5 person-plus-anything-describes", RR, DESCP, "        return bool(rs & person)"),
    ("H6 owner-description-without-owner", RR, """    return has_owner and rs <= _DESC_NAMED""", "    return rs <= _DESC_NAMED"),
    ("H7 no-describing-word-needed", RR, """    if not rs & _DESC_NAMED:
        return False""", """    if False:
        return False"""),
    ("H8 short-values-as-words", RR, HHLEN, HHLEN.replace(">= 6", ">= 3")),
    ("H9 short-values-never-hidden", RR, """            if 3 <= len(v) < 6 and ident not in hits and re.search(""",
     """            if False and ident not in hits and re.search("""),
    ("H10 short-value-without-the-person", RR, """                if who and any(re.search(rf"(?<!\\w){re.escape(w)}(?!\\w)", f) for w in who):""",
     "                if True:"),
    ("H11 stated-street-not-hidden", RR, """        if any(p.search(f) for p in self._addr_pats) or street_address_cue(s):""",
     """        if any(p.search(f) for p in self._addr_pats):"""),
    ("H12 owner-short-value-unnamed", RR, """        who = self.person_words(fld) or set(getattr(self, "owner_names", ()) or ())""",
     """        who = self.person_words(fld)"""),
    ("H13 chain-not-judged", RR, """    m = _EDGE_RE.match(s) if s.count("-[") == 1 else _LAST_HOP_RE.match(s)""",
     """    m = _EDGE_RE.match(s) if s.count("-[") == 1 else None"""),
    ("H14 number-first-street-unseen", RR, """\\d+|\\d+\\W+(?:[^\\W\\d_]{1,3}\\W+)?[^\\W\\d_]{4,}")""", """\\d+")"""),
    # ── recall: fact history ────────────────────────────────────────────────
    ("Y1 added-back-unsaid", RR, """            if _holds(m.group("id"), m.group("v")):""", "            if False:"),
    ("Y2 later-replaced-relabelled", RR, """        if not m or ", later replaced" in s:""", "        if not m:"),
    ("Y3 held-value-relabelled", RR, """        if _holds(ident, val):
            out.append(s)""", """        if False:
            out.append(s)"""),
    ("Y4 removed-line-twice", RR, r'''        if any(x.startswith(f"- {ident}: \"{val}\" ") for x in got):''', "        if False:"),
    ("Y5 whitespace-not-collapsed", RR, """        return _re.sub(r"\\s+", " ", str(v if v is not None else "")).strip()[:300].lower()""",
     """        return str(v if v is not None else "").strip()[:300].lower()"""),
    ("Y6 long-value-not-cut", RR, """.strip()[:300].lower()""", """.strip().lower()"""),
    ("Y7 joined-list-not-held", RR, """        return any(_norm(v) == want for v in fld.values) or _norm("; ".join(str(v) for v in fld.values)) == want""",
     """        return any(_norm(v) == want for v in fld.values)"""),
    ("Y8 value-read-to-first-dash", RR, """= (?P<v>.*?) — (?:since""", """= (?P<v>.*) — (?:since"""),
    ("Y9 recall-scrubs-before-check", ME, HCO, """    out = history_current_only([(scrub(ln) or ln) for ln in got] if callable(scrub) else got, idx)"""),
    ("Y10 recall-history-unchecked", ME, HCO, "    out = got"),
    ("Y11 unreadable-profile-history", ME, """    if profile_failed or idx is None:
        return []""", """    if profile_failed:
        return []"""),
    ("Y12 address-ask-not-opening-history", ME, """        return i in opened_l or (addr_open and i in addr_idents)""", "        return i in opened_l"),
    ("Y13 opened-field-still-excluded", ME, """        excl_closed = {x for x in excl if x not in opened_l and not (addr_open and x in addr_idents)}""",
     "        excl_closed = set(excl)"),
    ("Y14 address-scrubbed-when-asked", ME, """        if not addr_open:
            pats, repl = profile_memory.egress_scrubber()""", """        if True:
            pats, repl = profile_memory.egress_scrubber()"""),
    ("Y15 bus-history-unchecked", BU, """            if prof is not None and lines:
                from ..memory.recall_rules import history_current_only, owner_index""",
     """            if False:
                from ..memory.recall_rules import history_current_only, owner_index"""),
    ("Y16 bus-history-unscrubbed", BU, """            if prof is not None and callable(scrub):
                lines = [scrub(ln) or ln for ln in lines]""", """            if False:
                lines = [scrub(ln) or ln for ln in lines]"""),
    # ── recall: what recall opened, and expand ──────────────────────────────
    ("O1 recall-opens-nothing", ME, """    if not rid or rid == "SYSTEM" or (not opened and not addr_open):""", "    if True:"),
    ("O2 second-recall-forgets-first", ME,
     """    _RECALL_OPENED[rid] = (frozenset(prev_open) | frozenset(opened or ()), bool(prev_addr or addr_open))""",
     """    _RECALL_OPENED[rid] = (frozenset(opened or ()), bool(addr_open))"""),
    ("O3 expand-blind-shows-streets", ME, """            if failed and _rr.street_like(s):""", "            if False:"),
    ("O4 expand-address-never-opened", ME, EXPALL, """        if all(h in opened for h in hits):"""),
    ("O5 expand-shows-every-hidden", ME, EXPALL, "        if True:"),
    ("O6 expand-in-public", ME, """    if _public():
        return ToolOutcome.rejected(_PUBLIC_RECALL_BLOCK, reason_code="owner_data_blocked")
    if not ref:""", """    if False:
        return ToolOutcome.rejected(_PUBLIC_RECALL_BLOCK, reason_code="owner_data_blocked")
    if not ref:"""),
    ("O7 expand-ungated", ME, """            return "\\n".join([_gate(ln) for ln in lines] + _gnotes)""",
     """            return "\\n".join(list(lines) + _gnotes)"""),
    # ── recall: health on egress ─────────────────────────────────────────────
    ("E1 health-families-ignored", EG, HPRED, "    return pu in HEALTH_PREDICATES"),
    ("E2 suffers-from-not-health", EG, """    r"^(?:SUFFERS_FROM|HAS_(?:CONDITIONS?|""", """    r"^(?:HAS_(?:CONDITIONS?|"""),
    ("E3 open-health-family", EG, """    r"|(?:MEDICAL|HEALTH|CHRONIC)_(?:CONDITIONS?|ISSUES?|PROBLEMS?|ILLNESS(?:ES)?|DISEASES?|DISORDERS?|PAIN|HISTORY)\"""",
     """    r"|(?:MEDICAL|HEALTH|CHRONIC)_\\w+\""""),
    ("E4 open-takes-family", EG, """    r"|TAKES_(?:MEDICATIONS?|MEDICINES?|MEDS|SUPPLEMENTS?|PILLS?|DRUGS?|INSULIN|VITAMINS?(?:_[A-Z0-9]{1,3})?)\"""",
     """    r"|TAKES_\\w+\""""),
    ("E5 common-health-words-protected", EG, HWORD, """        if len(w) < 5 or w in _HEALTH_NON_VALUES:"""),
    ("E6 short-health-words-protected", EG, HWORD, HWORD.replace("len(w) < 5", "len(w) < 3")),
    ("E7 health-word-exact", EG, """        out.append(re.compile(rf"(?<!\\w){re.escape(w[:6])}\\w*"))""",
     """        out.append(re.compile(rf"(?<!\\w){re.escape(w)}\\w*"))"""),
    ("E8 health-category-not-health", EG, """    if str(label or "").split(".", 1)[0].strip().lower() in HEALTH_CATEGORIES and "." in str(label or ""):""",
     "    if False:"),
    ("E9 health-none-protected", EG, """        forms = {v} if len(v) >= 4 and v not in _HEALTH_NON_VALUES else set()""",
     """        forms = {v} if len(v) >= 4 else set()"""),
    ("E10 graph-health-unprotected", EG, """        _protected = list(identifier_values(pm)) + health_graph_values(getattr(context, "graph_memory", None))""",
     """        _protected = list(identifier_values(pm))"""),
    ("E11 health-words-unchecked", EG, """            if not hit and field_kind(label) == "health":""", "            if False:"),
    ("E12 owner-said-health-word-refused", EG, """                if any(p.search(hay) and not p.search(said) for p in health_word_patterns(value)):""",
     """                if any(p.search(hay) for p in health_word_patterns(value)):"""),
    ("E13 date-is-a-phone", EG, """    return bool(_PHONE.search(_DATE_NOT_PHONE.sub(" ", str(text or ""))))""",
     """    return bool(_PHONE.search(str(text or "")))"""),
    # ── extraction: the material cut ────────────────────────────────────────
    ("X1 lead-ins-cut", AT, """        if _fold(head).strip().lower() in _OWN_COLON_HEADS or _own_colon_head(head):   # §4WM r2 (E6)""",
     """        if _fold(head).strip().lower() in _OWN_COLON_HEADS:"""),
    ("X2 after-colon-read", AT, """        text, cut = text[:i], True
        break""", """        cut = True
        break"""),
    ("X3 bullets-read", AT, """        if _BULLET_LINE.match(ln):
            cut = True""", """        if False:
            cut = True"""),
    ("X4 speaker-lines-read", AT, """        if _LABEL_LINE.match(ln) and not (""", """        if False and not ("""),
    ("X5 announced-material-read", AT, """        m = _ANNOUNCES_MATERIAL.search(ln)
        if m:""", """        m = None
        if m:"""),
    ("X6 sentence-before-material-lost", AT, """            if head:
                out.append(head)
            break""", """            if False:
                out.append(head)
            break"""),
    ("X7 any-sentence-before-lead-in", AT, """    return all(e in _BARE_ACKS for e in earlier if e)""", "    return True"),
    ("X8 ack-thanks-unknown", AT, """_BARE_ACKS = frozenset({"thanks", "thank you", "ok", "okay", "great",""",
     """_BARE_ACKS = frozenset({"thanks", "thank you", "ok", "okay","""),
    ("X9 good-news-unknown", AT, """"good news", "bad news", """, """"bad news", """),
    ("X10 about-me-is-a-lead-in", AT, """                 "thanks also", "thanks! also")""",
     """                 "thanks also", "thanks! also", "about me", "background", "some context")"""),
    # ── extraction: short answers ───────────────────────────────────────────
    ("Q1 question-need-not-say-you", AT, """    if not re.search(r"\\b(?:you|your|you'?re|yours)\\b", f):
        return False""", """    if False:
        return False"""),
    ("Q2 relatives-question-answers-for-owner", AT, """    if re.search(r"\\byour\\s+(?:[\\w-]+\\s+)?" + _RELATION + r"\\b", f, re.IGNORECASE):""",
     "    if False:"),
    ("Q3 named-person-question-answers-for-owner", AT, """    if any(w[0].isupper() and w != "I" for w in words[1:]):""", "    if False:"),
    ("Q4 past-and-wish-answer-for-owner", AT, QNOW, QNOW.replace("    return not re.search(", "    return True or not re.search(")),
    ("Q5 negative-answer-is-a-value", AT, """                if _NEGATIVE_ANSWER.search(_fold(flat)):""", "                if False:"),
    ("Q6 any-question-gives-its-kind", AT, """                elif not _question_about_owner_now(asked):
                    pass""", """                elif False:
                    pass"""),
    # ── extraction: digits and gates ────────────────────────────────────────
    ("Z1 digit-run-inside-another", AT, DIGITS, """    return all(d in t for d in _digit_runs(value))"""),
    ("Z2 claim-digits-unchecked", AT, """    if digits and not digits_in(value, claim.text):
        return False""", """    if False:
        return False"""),
    ("Z3 units-count-as-words", AT, """    words = _words(value) - _UNIT_WORDS - {"owner", "owners"}""",
     """    words = _words(value) - {"owner", "owners"}"""),
    ("Z4 owner-digits-unchecked", AT, """    if digits and not digits_in(value, " ".join(c.text for c in claims)):
        return None""", """    if False:
        return None"""),
    ("Z5 any-birth-year-follows", AT, """            if all(any(y in _birth_years(n, u, said_at) for n, u in ages) for y in years):""",
     "            if True:"),
    ("Z6 birth-year-other-words-unchecked", AT,
     """            if not ages or (rest_words and _coverage(rest_words, c.text) < 0.5) or not digits_in(rest, c.text):""",
     "            if not ages:"),
    ("Z7 negated-age-gives-a-year", AT, """            if c.negated:
                continue
            ages = _stated_ages(c.text)""", """            if False:
                continue
            ages = _stated_ages(c.text)"""),
    ("Z8 fact-names-unchecked", AT, """        if not re.search(r"(?<!\\w)" + re.escape(_fold(base)) + r"(?!\\w)", owner):
            return None""", """        if False:
            return None"""),
    ("Z9 fact-digits-unchecked", AT, """    if not digits_in(rest, owner):
        return None""", """    if False:
        return None"""),
    ("Z10 fact-one-word-enough", AT, """    got = claims_said(letters, claims, minimum=0.5, digits=False)""",
     """    got = claims_said(letters, claims, minimum=1e-9, digits=False)"""),
    ("Z11 work-address-is-home", AT, """               and not _NOT_HOME_ADDRESS.search(c.text) for c in claims)""", "               for c in claims)"),
    ("Z12 standing-wish-is-a-request", AT, REQ, "    return bool(_REQUEST_FACT.search(t))"),
    ("Z13 requests-stored", AT, REQ, "    return False"),
    ("Z14 cut-message-skipped", AT, """    if why["role_play"] or why["reported"]:
        return \"\"""", """    if False:
        return \"\""""),
    ("Z15 long-acks-skipped", AT, """    if len(words) <= 5 and all(w in _ACK_WORDS for w in words):""",
     """    if all(w in _ACK_WORDS for w in words):"""),
    ("Z16 question-with-statement-skipped", AT, """    if not why["other"] and why["question"]:""", """    if why["question"]:"""),
    ("Z17 bidi-kept", AT, CTRL, CTRL.replace("\\u202a-\\u202e", "")),
    ("Z18 surrogates-kept", AT, CTRL, CTRL.replace(r"\ud800-\udfff", "")),
    ("Z19 nul-kept", AT, CTRL, CTRL.replace(r"[\x00-\x08", r"[\x01-\x08")),
    # ── extraction: the extractor's profile write (core/agent.py) ───────────
    ("K1 extractor-writes-the-name", AG, """            if field == "root.name":
                _not_written(field, "the owner's name""", """            if False:
                _not_written(field, "the owner's name"""),
    ("K2 relative-age-written", AG, AGE, """            if key == "age":"""),
    ("K3 own-age-written", AG, AGE, """            if key.endswith("_age"):"""),
    ("K4 any-address-is-home", AG, """            if field == "root.address" and not _home_said(raw, claims):""", "            if False:"),
    ("K7 protected-store-not-retried", AG, """            if str(_res).startswith("Error"):""", "            if False:"),
    # ── extraction: hidden values, owner node, marks, tags ──────────────────
    ("K13 street-name-not-hidden", AG, """                if re.search(r"(?<!\\w)" + stem + r"\\w*", tf):""", "                if False:"),
    ("K14 hidden-value-not-hidden", AG, """                    if len(v) >= 6 and v in tf:""", "                    if False:"),
    ("K15 description-words-not-hidden", AG, """                    if _DESCRIPTION_KEY.search(str(k).lower()):""", "                    if False:"),
    ("K16 one-description-word-hides", AG, HDESC, """                            if hit * 2 >= len(dw):"""),
    ("K17 two-of-many-description-words-hide", AG, HDESC, """                            if hit >= 2:"""),
    ("K18 visible-values-hidden", AG, """                    if not v or profile_memory.is_on_demand(cat, k, fields, value=it) is not True:""",
     """                    if not v:"""),
    ("K19 empty-value-states-a-fact", AG, STATESV, """            if not words <= have:"""),
    ("K20 no-values-state-the-fact", AG, """        if not vals:
            return False
        have = set(_nv(fact))""", """        if not vals:
            return True
        have = set(_nv(fact))"""),
    ("K21 stopwords-needed", AG, """            words = {w for w in _nv(v) if w not in _STOP}""", """            words = set(_nv(v))"""),
    ("K22 respelling-marks", AG, RMARK, "        return True"),
    ("K23 richer-respelling-marks", AG, RMARK, RMARK.replace('("same", "new_richer")', '("same",)')),
    ("K24 no-note-marks", AG, """        if not olds:
            return False
        return any(_rel""", """        if not olds:
            return True
        return any(_rel"""),
    ("K25 owner-alias-case-sensitive", AG, OWNALIAS, """        if isinstance(v, str) and v in (_OWNER_NODE_ALIASES - {"user"}):"""),
    ("K26 owner-alias-kept", AG, OWNALIAS, "        if False:"),
    ("K27 myself-not-the-owner", AG, """_OWNER_NODE_ALIASES = frozenset({"me", "i", "myself", "the user", "user", "owner", "the owner"})""",
     """_OWNER_NODE_ALIASES = frozenset({"me", "i", "the user", "user", "owner", "the owner"})"""),
    ("K36 owner-word-not-the-owner", AG, """_OWNER_NODE_ALIASES = frozenset({"me", "i", "myself", "the user", "user", "owner", "the owner"})""",
     """_OWNER_NODE_ALIASES = frozenset({"me", "i", "myself", "the user", "user"})"""),
    # ── §4WM r4: the extractor's sync only adds ─────────────────────────────
    ("K37 extractor-sync-deletes", AG, """                await sync_owner_mirrors(cat, key, pm, gm, ms, additive=True)""",
     """                await sync_owner_mirrors(cat, key, pm, gm, ms)"""),
    ("K28 others-name-edges-dropped", AG, """    if str(triplet.get("subject") or "").strip().lower() != "user":
        return False
    p = """, """    if False:
        return False
    p = """),
    ("K29 goes-by-not-a-name", AG, """_OWNER_NAME_PREDICATES = frozenset({"HAS_NAME", "IS_NAMED", "NAME", "CALLED", "GOES_BY", "NAMED"})""",
     """_OWNER_NAME_PREDICATES = frozenset({"HAS_NAME", "IS_NAMED", "NAME", "CALLED", "NAMED"})"""),
    ("K30 name-edges-written", AG, """                    if _names_the_owner(_t, _canon):""", "                    if False:"),
    ("K31 tag-prints-the-text", AG, """    return f"[{kind}, {len(t)} chars, id {hashlib.sha256(t.encode('utf-8', 'replace')).hexdigest()[:8]}]\"""",
     """    return f"[{kind}] {t[:80]}\""""),
    ("K32 extractor-logs-the-fact", AG, """                    return _item_tag("fact", text)""", "                    return str(text)[:limit]"),
    ("K33 hidden-fact-stored", AG, """                if fact and _holds_hidden_value(_pm_log, fact):""", "                if False:"),
    ("K34 field-meta-for-any-fact", AG,
     """                    if len(_fields_here) == 1 and _fact_states_values(fact, _field_values.get(_fields_here[0])):""",
     """                    if len(_fields_here) == 1:"""),
    ("K35 extractor-supersedes", AG, """                                                    supersede=False,""",
     """                                                    supersede=True,"""),
    # ── extraction: journal re-queues ───────────────────────────────────────
    ("J1 non-text-content-read", AG, """                    if not isinstance(content, str):
                        raise TypeError""", """                    if False:
                        raise TypeError"""),
    ("J2 malformed-reply-dropped", AG, """                    raise _RetryableConsolidation(f"malformed server reply ({type(_me).__name__})") from None""",
     """                    return "failed\""""),
    ("J3 degraded-profile-read", AG, """                    if getattr(_pm_chk, "_degraded", False) is True:
                        raise _RetryableConsolidation(""", """                    if False:
                        raise _RetryableConsolidation("""),
    ("J4 gate-error-dropped", AG, """                _gates_started = True""", "                _gates_started = False"),
    ("J5 gate-retried-twice", AG, GATE, GATE.replace("<", "<=")),
    ("J6 gate-shares-retries", AG, """                retries = int(item.get("gate_retries", 0) or 0)""",
     """                retries = int(item.get("retries", 0) or 0)"""),
    ("J7 gate-retry-uncounted", AG, """                    item["gate_retries"] = retries + 1""", """                    item["gate_retries"] = retries"""),
    ("J8 gate-cap-2", JR, """JOURNAL_MAX_GATE_RETRIES = 1""", "JOURNAL_MAX_GATE_RETRIES = 2"),
    ("J9 gate-counter-in-the-key", JR, """            _volatile = ("retries", "node_down", "timeouts", "gate_retries")""",
     """            _volatile = ("retries", "node_down", "timeouts")"""),
]
FORCE: dict = {}
#: the repair script is loaded from its path, which coverage does not map: its own test file only
ONLY: dict = {m[0]: ["tests/test_4wm_stores.py"] for m in MUT if m[1] == RP}
# a module-level regex is "covered" only by the test that first imported the module
ONLY["H14 number-first-street-unseen"] = ["tests/test_4wm_recall.py"]
PINS = ["tests/test_4wm_stores.py", "tests/test_4wm_recall.py", "tests/test_4wm_extraction.py",
        "tests/test_4wl_home_area.py", "tests/test_4mr_verification.py", "tests/test_4qm_fact_ledger.py"]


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
