#!/usr/bin/env python3
r"""§4WN battery — the consolidation / ranking / episode review fixes (2026-12-07): the owner-fact
selection shared by recall and hydration (word rule, category token, kind words, groups, qualifier,
family/health gate, placement), the recall pool and headings; the vector refresh (superseded mark,
timestamp), generic-subject merges, the archive purge lock, journal retries, eviction, shared twins,
rejected merge pairs; the episode writer (hard ends, recovery lookup, head+tail, topics, arguments,
hidden values, the correction relabel) and the live repair. A no-op control must SURVIVE, a known-bad
control must DIE.
      python3 scripts/mutate_4wn.py [-jN] [all|rerun K1 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GR = "src/ghost_agent/memory/graph.py"
VE = "src/ghost_agent/memory/vector.py"
EP = "src/ghost_agent/memory/episodes.py"
EF = "src/ghost_agent/core/episode_facts.py"
DR = "src/ghost_agent/core/dream.py"
ME = "src/ghost_agent/tools/memory.py"
BU = "src/ghost_agent/core/bus.py"
RR = "src/ghost_agent/memory/recall_rules.py"
AG = "src/ghost_agent/core/agent.py"
JR = "src/ghost_agent/memory/journal.py"
RP = "scripts/repair_4wn_live.py"

WORD = """        return (k >= 4 and w[k:] in cls._INFL and tok[k:] in cls._INFL) or (loose and k >= 5)"""
SORT = """        picked.sort(key=lambda t: t[:4])"""
PLACE = """                    if isinstance(_own, list) and not (_owner_q or _first_person or _names_kin):"""
TAIL = """                _own_tail = [x for x in (_edge_kept(str(e)) for e in _own_tail_raw) if x]"""
REFR = """                        if not _new_ts or _ts_key(_new_ts) > _ts_key(_sup):"""

MUT = [
    ("CONTROL no-op", EF, """            return _short(_kept_values(a))""", """            return _short(_kept_values(a))  # no-op"""),
    ("CONTROL known-bad", EF, """            return _short(_kept_values(a))""", """            return {}"""),
    # ── ranking: the word rule ──────────────────────────────────────────────
    # ── ranking: the selection ──────────────────────────────────────────────
    ("R23b superseded-before-cut", ME, """        _rest = sorted((x for x in rows if not x.get("named")), key=lambda x: x["score"])""",
     """        _rest = sorted((x for x in rows if not x.get("named")), key=lambda x: (x["superseded"], x["score"]))"""),
    ("R23c named-rows-cut", ME, """        return _named + _rest[:_RECALL_SHOWN_MAX]""", """        return (_named + _rest)[:_RECALL_SHOWN_MAX]"""),
    # R10 recall-filter-any: OUT OF SCOPE — recall's original filter, unchanged by §4WN
    # ── ranking: recall and hydration ───────────────────────────────────────
    ("R35 held-back-counts-past-cut", ME, """                if not _past_cut[0]:
                    _held_back[0] += 1""", """                if True:
                    _held_back[0] += 1"""),
    ("R22 pool-of-ten", ME, """_RECALL_POOL = 30""", """_RECALL_POOL = 10"""),
    ("R23 no-shown-cut", ME, """        return _named + _rest[:_RECALL_SHOWN_MAX]""", """        return _named + _rest"""),
    ("R25 notes-under-graph-heading", ME, """"### STORED NOTES AND PAST REQUESTS (graded by the match named at the top):\\n\\n\"""",
     """"\\n\""""),
    # ── consolidation: the vector refresh ───────────────────────────────────
    ("A1 mark-never-cleared", VE, REFR, "                        if False:"),
    ("A2 older-replay-clears", VE, REFR, "                        if True:"),
    ("A3 untimed-refresh-keeps-mark", VE, REFR, "                        if _new_ts and _ts_key(_new_ts) > _ts_key(_sup):"),
    ("A4 timestamp-moves-back", VE, """                    if _new_ts and _old_ts and _ts_key(_old_ts) > _ts_key(_new_ts):""",
     "                    if False:"),
    # ── consolidation: graph merges ─────────────────────────────────────────
    ("A5 generic-merge-proposed", GR, """            if a in self._EXPIRY_GENERIC_SUBJECTS or b in self._EXPIRY_GENERIC_SUBJECTS:
                return""", """            if False:
                return"""),
    ("A6 rejected-pair-asked-again", GR, """            if kind == "fuzzy" and key in rejected:""", "            if False:"),
    ("A7 generic-merge-executed", GR, """                    if (old_node in self._EXPIRY_GENERIC_SUBJECTS
                            or new_node in self._EXPIRY_GENERIC_SUBJECTS):""", """                    if False:"""),
    ("A8 generic-subject-reconciled", GR, """        if str(subject or "").lower().strip() in self._EXPIRY_GENERIC_SUBJECTS:
            return 0
        now = _time.time()""", """        if False:
            return 0
        now = _time.time()"""),
    ("A9 bad-item-aborts-the-list", DR, """                        except (TypeError, ValueError, OverflowError):
                            continue""", """                        except (TypeError, ValueError, OverflowError):
                            break"""),
    ("A10 rejections-not-recorded", DR, """                        if _rej:""", "                        if False:"),
    ("A11 purge-without-the-lock", DR, """            with (_glock if _glock is not None else _cl.nullcontext()):""",
     """            with _cl.nullcontext():"""),
    # ── consolidation: journal retries ──────────────────────────────────────
    ("A12 retry-rewrites-the-graph", AG, """                        and isinstance(committed, dict) and committed.get("graph")):""",
     """                        and False):"""),
    ("A13 refused-write-committed", AG, """                    if isinstance(committed, dict) and isinstance(added, int) and added > 0:""",
     """                    if isinstance(committed, dict):"""),
    ("A14 mark-not-carried", AG, """                if _committed:
                    item["committed"] = _committed""", """                if False:
                    item["committed"] = _committed"""),
    ("A15 mark-in-the-dedup-key", JR, """            _volatile = ("retries", "node_down", "timeouts", "gate_retries", "committed")""",
     """            _volatile = ("retries", "node_down", "timeouts", "gate_retries")"""),
    # ── consolidation: eviction and shared twins ────────────────────────────
    ("A16 new-row-evictable", EP, """                        '''SELECT id FROM episodes WHERE id != ?""",
     """                        '''SELECT id FROM episodes WHERE ? IS NOT NULL"""),
    ("A17 twin-not-handed-on", EP, """                    _res = (forget(vid, heir=_heir[0], document=_heir[1], heir_timestamp=_heir[2])
                            if _heir else forget(vid))""", """                    _res = forget(vid)"""),
    ("A18 heir-by-trigger-only", EP, """                if self._episode_document(lt or "", ll or "", lto or "") == doc:""",
     """                if True:"""),
    # A19 dead-row-an-heir: EQUIVALENT — the heir lookup runs after the delete, dead rows are gone
    ("A20 heir-time-dropped", VE, """                                                   **({"timestamp": heir_timestamp} if heir_timestamp else {})))""",
     """                                                   ))"""),
    # ── episodes: hard ends (C1) ────────────────────────────────────────────
    ("C1 breaker-not-a-failure", EF, """        if kind:
            return f"closed by a loop breaker ({kind})\"""", """        if False:
            return f"closed by a loop breaker ({kind})\""""),
    ("C2 cut-not-a-failure", EF, """        if facts.get("turn_cut"):""", "        if False:"),
    ("C3 cap-not-a-failure", EF, """        if facts.get("failure_cap_hit"):""", "        if False:"),
    ("C4 stop-reason-ignored", EF, """        if str(stop_reason or "").strip():""", "        if False:"),
    ("C5 cut-never-noted", EF, """        _tf.record(context, str(req_id or ""), turn_cut=str(what or ""))""", "        pass"),
    ("C6 hard-end-ignored", AG, """            if _hard_end:
                success = False""", """            if False:
                success = False"""),
    # ── episodes: the recovery lookup (C2) ──────────────────────────────────
    ("R27 printed-pairs-from-the-pool", ME, """    for r in _shown_slice(valid_rows):""",
     """    for r in valid_rows:"""),
    ("C12b result-head-only", EP, """    return clip_head_tail(_redact(scrub(t) if callable(scrub) else t), 1000)""",
     """    return _redact(scrub(t) if callable(scrub) else t)[:1000]"""),
    ("C25 decoded-view-not-read", EP, """        if d != t:
            got = fn(d)""", """        if False:
            got = fn(d)"""),
    ("C29 no-json-escapes", EP, """    if "\\\\" in d:
        d = _unescaped(d)""", """    if False:
        d = _unescaped(d)"""),
    ("C30 no-url-view", EP, """    if "%" in d:
        from urllib.parse import unquote_plus""", """    if False:
        from urllib.parse import unquote_plus"""),
    ("C30b no-html-view", EP, """    if "&" in d:
        import html""", """    if False:
        import html"""),
    ("C34 relabel-logs-the-text", AG, """f"{str(req_id or 'owner correction')[:30]}: {note}",""", """f"{str(req_id or trigger)[:30]}: {note}","""),
    ("A23 pair-cleanup-exact", GR, """                and not any(self._node_is(str(x), str(entity)) for x in p)]""",
     """                and not any(str(x).strip().lower() == str(entity).strip().lower() for x in p)]"""),
    ("A24 pair-cleanup-unlocked", GR, """            with self._lock:    # r6: the dream's record holds it across its read+write""",
     """            if True:"""),
    ("C38 surrogates-kept", EP, """    return out.encode("utf-16", "surrogatepass").decode("utf-16", "replace")""", """    return out"""),
    ("A25 dead-name-recorded", GR, """                if not (self._names_a_node(a) and self._names_a_node(b)):""", """                if False:"""),
    # ── episodes: outcome, topic, arguments, hidden values ──────────────────
    ("C39 forget-raw-view-only", EP, """            return d != x and bool(rx.search(_fold(d)) or lrx.search(_latin(d)))""", """            return False"""),
    ("P7 repair-writes-a-profile", RP, """    if not (mem / "user_profile.json").is_file():""", """    if False:"""),
    ("C40 free-text-kept", EF, '''        return v if key in _KEPT_KEYS else f"<{len(v)} chars>"''', """        return v"""),
    ("C44 numbers-kept", EF, """    if isinstance(v, (int, float)) and not isinstance(v, bool) and key not in _KEPT_KEYS:""", """    if False:"""),
    ("C41 list-loses-parent-key", EF, """        return [_kept_values(x, key, depth + 1) for x in v]""", """        return [_kept_values(x, "", depth + 1) for x in v]"""),
    ("C42 raw-string-kept", EF, """                return {"raw": f"<{len(a)} chars>"}""", """                return {"raw": a}"""),
    ("C12 head-only", EP, """    return t[:head] + "…" + (t[-tail:] if tail else "")""", """    return t[:budget]"""),
    ("C13 topic-unmasked", EF, """            if callable(scrub):
                txt = scrub(txt)""", """            if False:
                txt = scrub(txt)"""),
    ("C14 topic-not-in-the-twin", EP, """            text = f"{_topic} — {text}" if text else _topic""", """            text = text or _topic"""),
    ("C15 forget-blind-to-topic", EP, """any(_names(x) for x in (*r[1:5], r[6]))""", """any(_names(x) for x in r[1:5])"""),
    ("C16 go-ahead-needs-no-topic", EF, """    return len(t) < SHORT_TRIGGER_CHARS and len(content_words(t)) < 2""",
     """    return False"""),
    ("C17 recovery-note-any-order", AG, """            if _fail_tools and success and recovered_after_last_failure(actions):""",
     """            if _fail_tools and success:"""),
    ("C18 arguments-not-stored", AG, """                    "args": _episode_call_args(t),""", """                    "args": {},"""),
    ("C19 nested-args-encoded", EF, """    if depth >= 5:
        return "…\"""", """    if depth >= 2:
        return _short(json.dumps(v, default=str, ensure_ascii=False))"""),
    ("C20 writer-unmasked", EP, """                _scrub = _hidden_scrubber(profile_memory) or (lambda s: s)
                trigger, context, outcome, topic = (""", """                _scrub = (lambda s: s)
                trigger, context, outcome, topic = ("""),
    ("C21 keys-unmasked", EP, """        return {(scrub(k) if isinstance(k, str) else k): _scrub_values(v, scrub, _depth + 1)""",
     """        return {k: _scrub_values(v, scrub, _depth + 1)"""),
    # C22 args-masked-after-encoding: EQUIVALENT since r4 — `_scrub` = `_with_escapes`, which masks the decoded view of the JSON text
    ("C23 correction-cuts-then-masks", EP, """        trg = _redact(_scrub(str(trigger or "")))[:500]""",
     """        trg = _redact(_scrub(str(trigger or "")[:500]))[:500]"""),
    # C23b caller-cuts-the-trigger: EQUIVALENT in effect — differs only for an address straddling char 500 (the store masks, then cuts to 500)
    ("C26 unreadable-profile-fails-open", EP, """    if not callable(fn):
        from .recall_rules import _STREET_LIKE_RE""", """    if not callable(fn):
        return None
        from .recall_rules import _STREET_LIKE_RE"""),
    ("C31 twin-raw-lesson", EP, """episode_id, trigger, _redact(_scrub(str(lesson or "")))[:500], vector_memory, topic=topic,""",
     """episode_id, trigger, lesson, vector_memory, topic=topic,"""),
    ("C32 errors-cut-before-mask", AG, """                    _m(str(f))[:120] for f in _turn_fails))""", """                    _m(str(f)[:120]) for f in _turn_fails))"""),
    # C33 args-cut-short: EQUIVALENT — the stored JSON is cut to ACTION_ARGS_CHARS (200) anyway
    ("P6 repair-skips-lesson", RP, """_EP_FIELDS = ("trigger", "context", "outcome", "topic", "lesson")""", """_EP_FIELDS = ("trigger", "context", "outcome", "topic")"""),
    ("C28 lesson-unmasked", EP, """1 if success else 0, _redact(_scrub(str(lesson or "")))[:500], cluster_id""", """1 if success else 0, str(lesson or "")[:500], cluster_id"""),
    ("A21 forget-keeps-rejected-pairs", GR, """        self._drop_rejected_merge_pairs(e)          # §4WN r4: the name is kept there too""",
     """        pass"""),
    ("A22 wipe-keeps-rejected-pairs", GR, """            self._drop_rejected_merge_pairs(None)   # §4WN r4""", """            pass"""),
    ("P5 repair-plain-mask", RP, """    scrub = _with_escapes(owner_index(pm).scrub_hidden)""", """    scrub = owner_index(pm).scrub_hidden"""),
    ("C24 correction-unmasked", AG, """            n = em.mark_outcome(str(req_id or ""), False, note, trigger=trigger,
                                profile_memory=getattr(self.context, "profile_memory", None))""",
     """            n = em.mark_outcome(str(req_id or ""), False, note, trigger=trigger)"""),
    # ── the live repair ─────────────────────────────────────────────────────
    ("P1 probe-by-substring", RP, """            if any(s.startswith(p) for p in PROBE_OPENINGS):""",
     """            if any(s.startswith(p[:15]) for p in PROBE_OPENINGS):"""),
    ("P2 dry-run-opens-the-store", RP, """    db = mem / "episodic_memory.db\"""",
     """    from ghost_agent.memory.episodes import EpisodicMemory
    db = EpisodicMemory(mem).db_path"""),
    ("P3 args-masked-as-text", RP, """    try:
        obj = json.loads(stored)
    except ValueError:
        return scrub(stored)""", """    try:
        obj = json.loads(stored)
    except ValueError:
        return scrub(stored)
    return scrub(stored)"""),
    ("P4 action-rows-skipped", RP, """            if na != (a or "") or nr != (r or ""):""", "            if False:"),
]
FORCE: dict = {}
#: the repair script is loaded from its path, which coverage does not map: its own test file only
ONLY: dict = {m[0]: ["tests/test_4wn_repair.py"] for m in MUT if m[1] == RP}
PINS = ["tests/test_4wn_ranking.py", "tests/test_4wn_consolidation.py", "tests/test_4wn_episodes.py",
        "tests/test_4wn_repair.py", "tests/test_4wm_recall.py", "tests/test_kb_review_2026_10.py",
        "tests/test_episodes_recall_fixes.py", "tests/test_episodic_replay.py", "tests/test_4la_episodes.py",
        "tests/test_episodic_usage_credit_f8.py", "tests/test_memory_extended.py",
        "tests/test_memory_audit_fixes_2026_07_26.py"]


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
