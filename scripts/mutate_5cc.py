#!/usr/bin/env python3
r"""§5CC battery — the owner's message read by the main model in one call: the prompt's answer (`selfhood/reading.py`),
the call and the mood (`selfhood/sentiment.py`), what the intent does (`selfhood/intent.py`), the judge's gate
(`core/agent.py`, `distill/user_correction.py`) and the day's counts (`selfhood/days.py`).
Coverage-selected, parallel (scripts/battery_cov.py); the real src/ is never mutated. A no-op control must
SURVIVE, a known-bad control must DIE.      python3 scripts/mutate_5cc.py [-jN] [all|rerun M1 M2 …|check]
"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD = "src/ghost_agent/selfhood/reading.py"
SE = "src/ghost_agent/selfhood/sentiment.py"
IN = "src/ghost_agent/selfhood/intent.py"
DY = "src/ghost_agent/selfhood/days.py"
AG = "src/ghost_agent/core/agent.py"
UC = "src/ghost_agent/distill/user_correction.py"
MO = "src/ghost_agent/selfhood/mood.py"
SK = "src/ghost_agent/core/self_knowledge.py"
MUT = [
    ('CONTROL no-op', RD, 'def parse(line) -> Optional[Dict[str, str]]:', 'def parse(line) -> Optional[Dict[str, str]]:  # no-op'),
    ('CONTROL known-bad', RD, '    if "intent" not in got:\n        return None', '    return None'),
    # the line
    ('R1 tail-dropped', RD, 'text[:MAX_CHARS - TAIL_CHARS] + " … " + text[-TAIL_CHARS:]', 'text[:MAX_CHARS]'),
    ('R2 conflict-taken', RD, '        if got.get(k, v) != v:', '        if False:'),
    ('R3 strange-word-taken', RD, '        if v not in FIELDS[k]:', '        if False:'),
    ('R4 strange-word-refused', RD, '            if k == "intent":\n                return None\n            v', '            return None\n            v'),
    ('R4b strange-intent-taken', RD, '            if k == "intent":\n                return None\n            v', '            v'),
    ('R5 missing-field-refused', RD, 'if "intent" not in got:', 'if len(got) != len(FIELDS):'),
    ('R6 capitals-refused', RD, '.lower().replace("`", " ").split()', '.replace("`", " ").split()'),
    ('R6b backticks-refused', RD, '.lower().replace("`", " ").split()', '.lower().split()'),
    ('R7 commas-refused', RD, 'v = v.strip(",.;")', 'v = v'),
    ('R8 frustration-is-annoyance', RD, '"frustrated": "frustration"', '"frustrated": "annoyance"'),
    ('R9 pleased-without-feeling', RD, 'emotions["admiration"] = 1.0', 'pass'),
    ('R10 displeased-keeps-own-frustration', RD, '        emotions.pop("frustration", None)\n', ''),
    ('R11 anger-lost', RD, '"anger" if feeling == "angry" else "annoyance"', '"annoyance"'),
    ('R12 badnews-without-sadness', RD, '        emotions["sadness"] = 1.0\n    if toward', '        pass\n    if toward'),
    ('R13 badnews-not-negative', RD, 'if toward == "displeased" or bad:', 'if toward == "displeased":'),
    ('R14 happy-news-neutral', RD, 'elif toward == "pleased" or feeling in _UPBEAT:', 'elif toward == "pleased":'),
    ('R15 own-trouble-neutral', RD, 'label = "negative" if feeling in _UNHAPPY else "neutral"', 'label = "neutral"'),
    ('R16 chat-unmapped', RD, '"reply" if got["intent"] == "chat" else got["intent"]', 'got["intent"]'),
    ('R17 urgent-inverted', RD, '1.0 if got["urgent"] == "yes" else 0.0', '0.0 if got["urgent"] == "yes" else 1.0'),
    ('R18 no-feeling-empty', RD, '"emotions": emotions or {"neutral": 1.0}', '"emotions": emotions'),
    # when, and the call
    ('S1 switch-ignored', SE, '    if os.environ.get(ENV, "1").strip().lower() in ("0", "off", "false", "no"):\n        return False\n    try:', '    try:'),
    ('S2 one-slot-server-asked', SE, 'bool(worker_is_off_main(llm) or worker_shares_main(llm))', 'True'),
    ('S3 splash-not-asked', SE, 'bool(worker_is_off_main(llm) or worker_shares_main(llm))', 'bool(worker_is_off_main(llm))'),
    ('S4 waits-for-the-reply', SE, 'is_background=not worker_shares_main(llm)', 'is_background=True'),
    ('S5 may-fall-back-to-main', SE, 'off_main_only=True', 'off_main_only=False'),
    ('S6 thinks', SE, ', "chat_template_kwargs": no_think_kwargs()', ''),
    ('S7 uncut-call', SE, 'task_label="message reading"), TOTAL_TIMEOUT_S)', 'task_label="message reading"), 600)'),
    ('S8 failure-not-counted', SE, '        _failed(why, now_fn())\n', ''),
    ('S9 success-not-counted', SE, '    if BREAKER.ok(now_fn()):', '    if False:'),
    ('S10 asks-while-paused', SE, ' or not BREAKER.may_ask(now_fn()):', ':'),
    ('S11 intent-kept-when-off', SE, '        answer.pop("intent", None)\n', ''),
    ('S12 urgent-kept-when-off', SE, '        answer.pop("urgent", None)\n', ''),
    ('S13 reader-not-named', SE, '"reader": READER, ', ''),
    ('S14 praised-twice', SE, '        if praised:              # "thanks, perfect" is already one praise event', '        if False:'),
    ('S15 journal-mode-moves', SE, "            elif not _intent.acts(\"mood\"):", "            elif False:"),
    ('S16 waiter-not-released', SE, '        _note_reading(request_id, (answer or {}).get("emotions"), reading=answer)\n        if answer is None:\n            return False\n        got', '        if answer is None:\n            return False\n        _note_reading(request_id, (answer or {}).get("emotions"), reading=answer)\n        got'),
    ('S17 members-read', SE, '(is_member and not _intent.acts("members"))', 'False'),
    ('S18 whole-text-kept', SE, '"text": text[:JOURNAL_TEXT_CHARS]', '"text": text'),
    ('S19 text-in-the-failure-log', SE, 'got, why = None, type(exc).__name__', 'got, why = None, str(exc)'),
    # what the intent does
    ('I1 taken-at-nothing', IN, 'return lab if got[lab] >= TAKEN_MIN else ""', 'return lab'),
    ('I2 joke-under-unhappy', IN, '_AGAINST = {"banter": "negative", "venting": "positive"}', '_AGAINST = {"venting": "positive"}'),
    ('I3 vent-under-upbeat', IN, '_AGAINST = {"banter": "negative", "venting": "positive"}', '_AGAINST = {"banter": "negative"}'),
    ('I4 thanks-judged', IN, 'lab not in ("thanks", "greeting")', 'lab not in ("greeting",)'),
    ('I5 greeting-judged', IN, 'lab not in ("thanks", "greeting")', 'lab not in ("thanks",)'),
    ('I6 annoyed-thanks-not-judged', IN, ' or displeased(reading))', ')'),
    ('I7 unread-judged', IN, 'return bool(lab) and (lab not in', 'return (lab not in'),
    ('I8 patient-always', IN, 'return key if _felt(reading, _UNSURE_EMOTIONS) else ""', 'return key'),
    ('I9 brief-when-text-asked', IN, 'if text and not _asks_for_words(text) and not _unhappy(reading)', 'if text and not _unhappy(reading)'),
    ('I10 brief-in-distress', IN, 'not _asks_for_words(text) and not _unhappy(reading)', 'not _asks_for_words(text)'),
    ('I11 acknowledge-good-news', IN, '    if key == REG_ACKNOWLEDGE:\n        return key if _unhappy(reading) else ""', '    if key == REG_ACKNOWLEDGE:\n        return key'),
    ('I12 joke-under-unhappy-pitch', IN, '        if reading.get("label") == "negative":\n            return ""\n', ''),
    ('I13 joke-to-a-serious-character', IN, 'not HUMOUR_NO_JOKE < humour <= 2', 'not -3 < humour <= 2'),
    ('I14 annoyance-is-bad-news', IN, 'M.SENTIMENT_UNHAPPY - M.SENTIMENT_COLD', 'M.SENTIMENT_UNHAPPY'),
    ('I15 amused-bad-news', IN, '            and not _felt(reading, ("amusement",)))', '            )'),
    ('I16 bad-news-in-a-task', IN, 'if lab and lab not in ANSWERED_AS_SUCH and _own_bad_news', 'if lab and _own_bad_news'),
    ('I17 both-first', IN, 'NEVER_BESIDE = frozenset((frozenset((REG_URGENT, REG_ACKNOWLEDGE)),))', 'NEVER_BESIDE = frozenset()'),
    ('I18 frustration-moves-nothing', MO, '"embarrassment", "frustration"))', '"embarrassment"))'),
    # the judge's gate
    ('J1 gate-closed', AG, 'return isinstance(reading, dict) and it.may_correct(reading) is True', 'return False'),
    ('J2 gate-open', AG, 'return isinstance(reading, dict) and it.may_correct(reading) is True', 'return True'),
    ('J3 judge-switch-ignored', AG, '            if it is None or it.acts("judge") is not True:\n                return False\n            reading', '            if it is None:\n                return False\n            reading'),
    ('J4 reading-not-passed', AG, 'read_as_candidate=await self._message_may_correct()', 'read_as_candidate=False'),
    ('J5 candidate-ignored', UC, '            or bool(read_as_candidate))', '            )'),
    ('J6 own-words-rule-lost', UC, '        "- fixing their OWN words: the previous request itself had a mistyped, misheard, garbled or missing word, and "', '        "- "'),
    ('J7 no-prints-the-words', AG, 'str(last_user_content or "")[:80] if _contradicts else "(not shown)"', 'str(last_user_content or "")[:80]'),
    ('J8 judge-alone-is-a-full-correction', AG, 'if await self._correction_has_a_second_sign(messages, last_user_content):', 'if True:'),
    ('J9 every-yes-is-small', AG, 'if await self._correction_has_a_second_sign(messages, last_user_content):', 'if False:'),
    ('J10 phrase-is-no-sign', AG, '            if is_correction_candidate(text, self._prior_exchange(messages)[1]):\n                return True\n', ''),
    ('J11 displeasure-is-no-sign', AG, 'return it is not None and it.second_sign(reading) is True', 'return False'),
    ('J12 maybe-moves-nothing', AG, '                    self._mood_maybe_corrected()\n', '                    pass\n'),
    ('J13 maybe-from-anybody', AG, 'sm = _mood_model(self.context) if mood_moves_on_this_request(self.context) else None', 'sm = _mood_model(self.context)'),
    ('J14 maybe-as-big-as-a-correction', MO, 'return Event(EV_SENTIMENT_NEGATIVE[0], EV_SENTIMENT_NEGATIVE[1], CAUSE_MAYBE', 'return Event(EV_CORRECTION[0], EV_SENTIMENT_NEGATIVE[1], CAUSE_MAYBE'),
    ('J15 correcting-is-no-sign', IN, 'return top(reading) == "correcting" or displeased(reading)', 'return displeased(reading)'),
    ('D12 maybe-counted-as-a-tone', DY, 'for x in (*EVENT_CAUSES, M.CAUSE_MAYBE_CORRECTED))', 'for x in EVENT_CAUSES)'),
    # the hooks
    ('A1 wait-with-nobody-to-ask', AG, '        if not _s.enabled(llm):\n            return 0.0', '        if False:\n            return 0.0'),
    ('A2 told-read-where-it-is-not', SK, 'messages_read(getattr(context, "llm_client", None))', 'True'),
    # the day's counts
    ('D1 warm-under-unhappy', DY, '    return label != "negative"', '    return True'),
    ('D2 thanks-not-warm', DY, 'if thanks or cause == I.CAUSE_CONFIDED or', 'if cause == I.CAUSE_CONFIDED or'),
    ('D3 confiding-not-warm', DY, 'if thanks or cause == I.CAUSE_CONFIDED or', 'if thanks or'),
    ('D4 jokes-not-counted', DY, 'out["talk_banter"] += 1 if cause == I.CAUSE_BANTER else 0', 'out["talk_banter"] += 0'),
    ('D5 own-news-is-unhappy', DY, 'unhappy = felt(COLD_EMOTIONS) or (label == "negative" and not felt(M.SENTIMENT_UNHAPPY))', 'unhappy = felt(COLD_EMOTIONS) or label == "negative"'),
    ('D7 old-doubt-counted-as-tone', DY, 'not in _READABLE or _old_doubt(r):', 'not in _READABLE:'),
    ('D8 old-doubt-of-the-intent-counted', DY, ' or r.get("intent_held") in _OLD_DOUBTS)', ')'),
    ('D9 new-rows-doubted', DY, 'return "reader" not in r and (', 'return ('),
    ('D10 old-doubt-in-the-tones', DY, 'if not isinstance(emo, dict) or _old_doubt(r):', 'if not isinstance(emo, dict):'),
    ('D11 old-doubt-in-the-intents', DY, '            if not isinstance(r, dict) or _old_doubt(r):', '            if not isinstance(r, dict):'),
    ('D6 version-not-raised', DY, 'TALK_COUNT_VERSION = 3', 'TALK_COUNT_VERSION = 2'),
]
FORCE: dict = {}
ONLY: dict = {"D6 version-not-raised": ["tests/test_5cc_message_reading.py"]}
PINS = ["tests/test_5cc_message_reading.py", "tests/test_4ve_intent_register.py", "tests/test_4ve_intent_character.py",
        "tests/test_4uh_warmth.py", "tests/test_4up_character_eval.py", "tests/test_4uw_mood_fixes.py",
        "tests/test_4ub_mood_fixes.py", "tests/test_4xn_character.py", "tests/test_4vt_correction_judge.py",
        "tests/test_user_correction.py", "tests/test_5bh_rest.py", "tests/test_5bh_brief.py"]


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
    bad = [lab for lab, f, old, new in MUT if originals[f].count(old) != 1]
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
            return list(PINS), f"all {len(PINS)} pin files"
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
