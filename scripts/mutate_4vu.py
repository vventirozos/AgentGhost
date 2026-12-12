#!/usr/bin/env python3
r"""§4VU battery — what the humour and directness dials read (`selfhood/character.py`: `day_signals`, `_answers`,
`signal_scales`, `_day_weight`, the floors, `_propose_directness`, `_standing`, `_rule_made`, `_clocks`, `pull_line`,
`RULE_VERSION`, and the two places that hand `propose` the log: `daily`, `replay_path`) and the two sentences that say it (`view`,
`loop.banner`). Coverage-selected, parallel (scripts/battery_cov.py); the real src/ is never mutated. A no-op
control must SURVIVE, a known-bad control must DIE.      python3 scripts/mutate_4vu.py [-jN] [all|rerun M1 M2 …|check]
§4XN (rule 4): the anchors were repaired to the code as it is now (warmth and humour read a standing; H4, the
humour floor, is retired). ``scripts/mutate_4xn_char.py 4vu`` runs THIS list on its own private copies of src/.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CH = "src/ghost_agent/selfhood/character.py"
LP = "src/ghost_agent/selfhood/loop.py"
_F = '    faulted = (_count(rec, "thumbs_down") + _count(rec, "corrections")) / over_f if over_f else None'
_A = '    approved = _count(rec, "thumbs_up") / over_a if over_a else None'
# §4XN: ``day_signals`` returns one dict at its end (the intent branch no longer returns by itself)
_INTENT_RET = '    return {"warmth": _warmth_of(rec, intent), "humour": ease, "faulted": faulted, "approved": approved}' 
_OVER = '        return total[name] - max(0.0, total[other] or 0.0)'
_ASK = '        return over(name) is not None and over(name) >= need and len(more[name]) >= SHIFT_MIN_PULLS'
_NEED = '        need = SHIFT_IN if old * DIRECT_WAYS[name] < 0 else SHIFT_OUT'
_FALL = '        if made and total[name] is not None and total[name] <= -SHIFT_IN and len(less[name]) >= SHIFT_MIN_PULLS:'
_QUIET = '        elif made and len(held) >= DIRECT_FADE_DAYS:'
_NOW = '            if now > was + 1e-6:\n                return None'
_STAND = '            if to * at <= 0:\n                at = 0\n            elif abs(to) < abs(at):\n                at = to'
_HELD = '        held = [d for d in after if _answered(d)][-DIRECT_FADE_DAYS:]'
_LEFT = '        elif kind in (KIND_OWNER, KIND_VETO):\n            at, usual = clamp(r.get("to")), {}'
_FAR = '    return abs(at) > (abs(left) if left * at > 0 else 0)'
_JK = '    if kind == "faulted":\n        judged = _count(rec, "thumbs_down") + _count(rec, "corrections")\n    elif kind == "approved":\n        judged = _count(rec, "thumbs_up")\n    else:\n        judged = _judged(rec)'
_CNT = 'counted = max(_count(rec, "msgs_rated"), _count(rec, "said_read") if _has_said(rec) else 0,\n                  _count(own, "clean_turns") + _count(own, "trouble"))'
MUT = [
    ('CONTROL no-op', CH, 'def _answered(rec) -> bool:', 'def _answered(rec) -> bool:  # no-op'),
    ('CONTROL known-bad', CH, '    over_f, over_a = _answers(rec, "faulted"), _answers(rec, "approved")', '    over_f, over_a = 0, 0'),
    ('H1 joking-share-read-again', CH, _INTENT_RET, _INTENT_RET.replace('"humour": ease', '"humour": (_count(rec, "talk_banter") / max(1, _count(rec, "talk_read")) if _intent_on(intent) and _has_intent(rec) else ease)')),
    ('H2 no-humour-on-intent-days', CH, _INTENT_RET, _INTENT_RET.replace('"humour": ease', '"humour": (None if _intent_on(intent) and _has_intent(rec) else ease)')),
    ('H3 humour-scale-renamed', CH, 'return {"warmth": f"{SCALE_INTENT}/{_talk_variant(rec)}", "humour": "", "directness": direct}', 'return {"warmth": f"{SCALE_INTENT}/{_talk_variant(rec)}", "humour": "banter/x", "directness": direct}'),
    # (H4 humour-floor: retired with §4XN — humour reads a standing and has no spread floor)
    ('D1 faults-share-of-the-judged', CH, _F, _F.replace('/ over_f', '/ max(1, _judged(rec))')),
    ('D1b approval-share-of-the-judged', CH, _A, _A.replace('/ over_a', '/ max(1, _judged(rec))')),
    ('D2 unjudged-day-says-nothing', CH, _F, _F.replace('if over_f else None', 'if over_f and _judged(rec) else None')),
    ('D2b unjudged-day-no-approval', CH, _A, _A.replace('if over_a else None', 'if over_a and _judged(rec) else None')),
    ('D3 correction-counts-twice', CH, _F, _F.replace('+ _count(rec, "corrections"))', '+ 2 * _count(rec, "corrections"))')),
    ('D4 approval-taken-off-the-faults', CH, _F, _F.replace('(_count(rec, "thumbs_down") + _count(rec, "corrections"))', '(_count(rec, "thumbs_down") + _count(rec, "corrections") - _count(rec, "thumbs_up"))')),
    ('D4b faults-taken-off-the-approval', CH, _A, _A.replace('_count(rec, "thumbs_up") /', '(_count(rec, "thumbs_up") - _count(rec, "thumbs_down") - _count(rec, "corrections")) /')),
    ('D5 corrections-dropped', CH, _F, _F.replace('(_count(rec, "thumbs_down") + _count(rec, "corrections"))', '_count(rec, "thumbs_down")')),
    ('D6 thumbs-down-dropped', CH, _F, _F.replace('(_count(rec, "thumbs_down") + _count(rec, "corrections"))', '_count(rec, "corrections")')),
    ('D7 thumbs-down-read-as-approval', CH, _A, _A.replace('_count(rec, "thumbs_up") /', '(_count(rec, "thumbs_up") + _count(rec, "thumbs_down")) /')),
    ('D8 the-two-ways-swapped', CH, 'DIRECT_WAYS = {"faulted": -1, "approved": 1}', 'DIRECT_WAYS = {"faulted": 1, "approved": -1}'),
    ('A1 turns-only-without-messages', CH, _CNT, 'counted = _count(rec, "msgs_rated") or (_count(own, "clean_turns") + _count(own, "trouble"))'),
    ('A1b turns-only', CH, _CNT, 'counted = _count(own, "clean_turns") + _count(own, "trouble")'),
    ('A2 two-scale-names', CH, '    direct = SCALE_SHARE\n', '    direct = SCALE_SHARE + ("/msgs" if _count(rec, "msgs_rated") else "/turns")\n'),
    ('A3 short-quiet-day-not-read', CH, '    return max(counted, judged, DIRECT_MIN_ANSWERS) if judged else counted\n', '    return max(counted, judged, DIRECT_MIN_ANSWERS) if judged else (counted if counted >= DIRECT_MIN_ANSWERS else 0)\n'),
    ('A4 judged-not-a-floor', CH, '    return max(counted, judged, DIRECT_MIN_ANSWERS) if judged else counted\n', '    return max(counted, DIRECT_MIN_ANSWERS) if judged else counted\n'),
    ('A6 min-answers', CH, 'DIRECT_MIN_ANSWERS = 3', 'DIRECT_MIN_ANSWERS = 2'),
    ('A7 trouble-turns-not-answers', CH, _CNT, 'counted = max(_count(rec, "msgs_rated"), _count(rec, "said_read") if _has_said(rec) else 0,\n                  _count(own, "clean_turns"))'),
    ('A8 thin-judged-day-not-padded', CH, '    return max(counted, judged, DIRECT_MIN_ANSWERS) if judged else counted\n', '    return max(counted, judged) if judged else counted\n'),
    ('O1 other-rise-not-taken-off', CH, _OVER, '        return total[name]'),
    ('O2 other-fall-added', CH, _OVER, '        return total[name] - (total[other] or 0.0)'),
    ('O3 other-rise-taken-off-twice', CH, _OVER, '        return total[name] - 2 * max(0.0, total[other] or 0.0)'),
    ('P1 away-at-the-inner-bound', CH, _NEED, '        need = SHIFT_IN'),
    ('P2 back-at-the-outer-bound', CH, _NEED, '        need = SHIFT_OUT'),
    ('P2b bars-by-the-wrong-side', CH, _NEED, '        need = SHIFT_IN if old * DIRECT_WAYS[name] > 0 else SHIFT_OUT'),
    ('P3 one-clear-day-is-enough', CH, _ASK, _ASK.replace('>= SHIFT_MIN_PULLS', '>= 1')),
    ('P3b clear-days-either-way', CH, _ASK, _ASK.replace('len(more[name]) >= SHIFT_MIN_PULLS', 'len(more[name]) + len(less[name]) >= SHIFT_MIN_PULLS')),
    ('P4 two-days-read-are-enough', CH, 'if len(z) >= SHIFT_MIN_DAYS else None) for n, z in read.items()}', 'if len(z) >= 2 else None) for n, z in read.items()}'),
    ('P5 shifts-not-clamped', CH, '                    read[name].append(max(-SHIFT_CLAMP, min(SHIFT_CLAMP, z)))', '                    read[name].append(z)'),
    ('P6 evidence-window', CH, '        for d in mine[-EVIDENCE_DAYS:]:', '        for d in mine[-2 * EVIDENCE_DAYS:]:'),
    ('P7 quiet-way-counts-days-before-the-change', CH, '    after = [d for d in ordered if not (since and str(d.get("date") or "") <= since)]', '    after = list(ordered)'),
    ('P8 quiet-way-counts-the-day-of-the-change', CH, '    after = [d for d in ordered if not (since and str(d.get("date") or "") <= since)]', '    after = [d for d in ordered if not (since and str(d.get("date") or "") < since)]'),
    ('B1 no-way-back-by-falling', CH, _FALL, '        if False:'),
    ('B2 falling-at-the-outer-bound', CH, _FALL, _FALL.replace('<= -SHIFT_IN', '<= -SHIFT_OUT')),
    ('B3 falling-needs-one-clear-day', CH, _FALL, _FALL.replace('>= SHIFT_MIN_PULLS', '>= 1')),
    ('B4 the-other-kind-holds-it', CH, '        name = "faulted" if old < 0 else "approved"          # the kind that holds it off 0', '        name = "approved" if old < 0 else "faulted"          # the kind that holds it off 0'),
    ('B5 back-step-the-wrong-way', CH, '        step = 1 if old < 0 else -1\n        held', '        step = -1 if old < 0 else 1\n        held'),
    ('G1 no-quiet-way-back', CH, _QUIET, '        elif False:'),
    ('G2 quiet-weeks-wear-any-position', CH, _QUIET, _QUIET.replace('made and ', '')),
    ('G3 one-answered-day-is-enough', CH, _QUIET, _QUIET.replace('len(held) >= DIRECT_FADE_DAYS', 'len(held) >= 1')),
    ('G4 more-than-before-ignored', CH, _NOW, '            if False:\n                return None'),
    ('G4b only-none-at-all-counts', CH, _NOW, '            if now > 0.0:\n                return None'),
    ('G4c compared-with-nothing', CH, '            was = _standing(rows, dial)[1].get(old, 0.0)', '            was = 0.0'),
    ('G4d compared-with-any-steps-usual', CH, '            was = _standing(rows, dial)[1].get(old, 0.0)', '            was = max(list(_standing(rows, dial)[1].values()) or [0.0])'),
    ('G4e must-be-under-the-usual', CH, _NOW, '            if now >= was and now > 0.0:\n                return None'),
    ('G4f days-without-a-number-read-as-none', CH, '            now = sum(got) / len(got) if got else 0.0', '            now = sum(got) / len(held) if got else 0.0'),
    ('G5 fade-days', CH, 'DIRECT_FADE_DAYS = 21', 'DIRECT_FADE_DAYS = 14'),
    ('G6 days-without-answers-count', CH, _HELD, '        held = list(after)[-DIRECT_FADE_DAYS:]'),
    ('G7 whole-time-since-the-change', CH, _HELD, '        held = [d for d in after if _answered(d)]'),
    ('G8 the-other-kinds-rate-compared', CH, 'got = [v for v in ((day_signals(d) or {}).get(name) for d in held) if v is not None]', 'got = [v for v in ((day_signals(d) or {}).get("approved" if name == "faulted" else "faulted") for d in held) if v is not None]'),
    ('U1 step-out-keeps-no-usual', CH, '    if before is not None and before == before and abs(new) > abs(old):', '    if False:'),
    ('U2 step-in-keeps-a-usual', CH, '    if before is not None and before == before and abs(new) > abs(old):', '    if before is not None and before == before:'),
    ('U3 usual-of-the-last-day-read', CH, '                    first.setdefault(name, date)', '                    first[name] = date'),
    ('U4 usual-of-the-other-number', CH, 'before = float(((usuals or {}).get(first.get(name, "")) or {}).get(name))', 'before = float(((usuals or {}).get(first.get(name, "")) or {}).get("approved" if name == "faulted" else "faulted"))'),
    ('U5 standing-reads-usual-of-steps-in', CH, '            if abs(to) > abs(was):                           # a step out: what it was measured against', '            if True:'),
    ('U6 standing-ignores-the-rows-usual', CH, '                    u = 0.0 if isinstance(r.get("usual"), bool) else float(r.get("usual") or 0.0)', '                    u = 0.0'),
    ('U7 owners-word-keeps-old-usuals', CH, '            at, usual = clamp(r.get("to")), {}', '            at = clamp(r.get("to"))'),
    ('N1 rule-inside-the-owners-word-ignored', CH, _STAND, '            pass'),
    ('N2 rule-across-zero-ignored', CH, _STAND, '            if abs(to) < abs(at) and to * at > 0:\n                at = to'),
    ('N3 rule-step-out-moves-the-owners-word', CH, _STAND, '            at = to if to * at > 0 else 0'),
    ('N4 another-dials-move-read', CH, '        elif r.get("dial") != dial:\n            continue\n        elif kind in (KIND_OWNER, KIND_VETO):', '        elif False:\n            continue\n        elif kind in (KIND_OWNER, KIND_VETO):'),
    ('M1 owner-setting-not-the-owners-word', CH, _LEFT, _LEFT.replace('(KIND_OWNER, KIND_VETO)', '(KIND_VETO,)')),
    ('M2 veto-not-the-owners-word', CH, _LEFT, _LEFT.replace('(KIND_OWNER, KIND_VETO)', '(KIND_OWNER,)')),
    ('M3 a-start-after-it-ignored', CH, '        if kind == KIND_START:\n            got = r.get("dials") if isinstance(r.get("dials"), dict) else START\n            at, usual =', '        if False:\n            got = r.get("dials") if isinstance(r.get("dials"), dict) else START\n            at, usual ='),
    ('M7 any-position-off-zero-is-the-rules', CH, _FAR, '    return abs(at) > 0'),
    ('M8 owners-other-side-holds-it', CH, _FAR, '    return abs(at) > abs(left)'),
    ('M9 at-the-owners-place-still-made', CH, _FAR, '    return abs(at) >= (abs(left) if left * at > 0 else 0) and at != 0'),
    ('M10 start-row-dials-ignored', CH, '            at, usual = clamp(got.get(dial, START.get(dial, 0))), {}', '            at, usual = clamp(START.get(dial, 0)), {}'),
    ('M11 no-log-means-zero', CH, '    at = clamp(START.get(dial, 0))\n    usual: Dict[int, float] = {}', '    at = 0\n    usual: Dict[int, float] = {}'),
    ('K1 thin-day-read-on-any-judgment', CH, _JK, '    judged = _judged(rec)'),
    ('K2 faults-kind-reads-thumbs-up', CH, _JK, _JK.replace('judged = _count(rec, "thumbs_down") + _count(rec, "corrections")', 'judged = _judged(rec)')),
    ('K3 approval-kind-reads-faults', CH, _JK, _JK.replace('        judged = _count(rec, "thumbs_up")', '        judged = _judged(rec)')),
    ('K4 weight-from-the-joint-count', CH, 'return max(0.0, min(1.0, _answers(rec, name if name in DIRECT_WAYS else "") / float(DIRECT_FULL_ANSWERS)))', 'return max(0.0, min(1.0, _answers(rec) / float(DIRECT_FULL_ANSWERS)))'),
    ('K5 inf-turns-stop-the-rule', CH, '    except (TypeError, ValueError, AttributeError, OverflowError):\n        return 0', '    except (TypeError, ValueError, AttributeError):\n        return 0'),
    ('C1 daily-hands-no-log', CH, '            moves = propose(usable, state, log_rows(home), through)', '            moves = propose(usable, state, [], through)'),
    ('C2 replay-hands-no-log', CH, '        for mv in _propose(seen, {"dials": dials, "pins": pins, "changed": changed}, out, done):', '        for mv in _propose(seen, {"dials": dials, "pins": pins, "changed": changed}, [], done):'),
    ('X2 fall-clear-days-either-way', CH, _FALL, _FALL.replace('len(less[name]) >= SHIFT_MIN_PULLS', 'len(less[name]) + len(more[name]) >= SHIFT_MIN_PULLS')),
    ('X3 others-rise-taken-off-the-fall', CH, _FALL, _FALL.replace('total[name] <= -SHIFT_IN', 'total[name] + max(0.0, total[other_ := next(n for n in DIRECT_WAYS if n != name)] or 0.0) <= -SHIFT_IN')),
    ('X4 rise-reason-counts-the-other', CH, '''f"spread; {len(more[name])} days clearly more, {len(less[name])} clearly fewer)")''', '''f"spread; {len(more[name])} days clearly more, {sum(len(v) for v in less.values())} clearly fewer)")'''),
    ('X7 fall-reason-counts-the-other', CH, '''f"a day's spread; {len(less[name])} days clearly fewer, {len(more[name])} clearly more) — what "''', '''f"a day's spread; {len(less[name])} days clearly fewer, {sum(len(v) for v in more.values())} clearly more) — what "'''),
    ('X10 story-days-list-the-days-below', CH, '"days_up": list(more["approved"]), "days_down": list(more["faulted"]),', '"days_up": list(more["approved"]) + list(less["faulted"]), "days_down": list(more["faulted"]) + list(less["approved"]),'),
    ('O4 owners-word-bounds-only-the-quiet-way', CH, _FALL, _FALL.replace('if made and total', 'if total')),
    ('O5 made-asked-of-the-wrong-position', CH, '        made = _rule_made(rows, dial, old)', '        made = _rule_made(rows, dial, old - step)'),
    ('Y1 one-clock-for-both-numbers', CH, '    clocks = _clocks(rows, dial, since, _real_date((state.get("changed") or {}).get(dial)))', '    clocks = {n: since for n in DIRECT_WAYS}'),
    ('Y2 clock-of-the-number-that-stepped-kept', CH, '                if n != by:\n                    was', '                if True:\n                    was'),
    ('Y3 clock-kept-past-an-owners-word', CH, '        if r.get("dial") != dial or r.get("kind") not in (KIND_MOVE, KIND_OWNER, KIND_VETO, KIND_UNPIN):', '        if r.get("dial") != dial or r.get("kind") not in (KIND_MOVE,):'),
    ('Y4 clock-kept-past-a-reset', CH, '        if is_reset_row(r):\n            break\n        if r.get("dial") != dial or r.get("kind") not in (KIND_MOVE, KIND_OWNER', '        if False:\n            break\n        if r.get("dial") != dial or r.get("kind") not in (KIND_MOVE, KIND_OWNER'),
    ('Y5 clock-of-a-move-the-stamp-does-not-name', CH, '                and (not stamp or _real_date(r.get("through")) == stamp)):', '                and True):'),
    ('Y6 kept-clock-later-than-the-dials', CH, '                    out[n] = was if (not since or was <= since) else since', '                    out[n] = was'),
    ('Y7 step-keeps-its-own-numbers-clock', CH, '"by": name, "clock": {other: clocks[other]}, "through": through}', '"by": name, "clock": {name: clocks[name]}, "through": through}'),
    ('Y8 step-names-the-other-number', CH, '"by": name, "clock": {other: clocks[other]}, "through": through}', '"by": other, "clock": {other: clocks[other]}, "through": through}'),
    ('Y9 step-row-without-its-day', CH, '"by": name, "clock": {other: clocks[other]}, "through": through}', '"by": name, "clock": {other: clocks[other]}, "through": ""}'),
    ('Y10 older-row-decides-the-clock', CH, '                    out[n] = was if (not since or was <= since) else since\n        break', '                    out[n] = was if (not since or was <= since) else since\n            break'),
    ('Y11 another-dials-row-ends-the-search', CH, '        if r.get("dial") != dial or r.get("kind") not in (KIND_MOVE, KIND_OWNER, KIND_VETO, KIND_UNPIN):\n            continue\n        by, kept', '        if r.get("dial") != dial or r.get("kind") not in (KIND_MOVE, KIND_OWNER, KIND_VETO, KIND_UNPIN):\n            break\n        by, kept'),
    ('U8 huge-usual-stops-the-rule', CH, '                except (TypeError, ValueError, OverflowError):\n                    u = 0.0', '                except (TypeError, ValueError):\n                    u = 0.0'),
    ('U9 usual-true-is-all-of-them', CH, '                    u = 0.0 if isinstance(r.get("usual"), bool) else float(r.get("usual") or 0.0)', '                    u = float(r.get("usual") or 0.0)'),
    ('U10 daily-drops-the-usual', CH, '                    _log(home, {"at": _iso(now), "kind": KIND_MOVE, "rule": RULE_VERSION, **mv})', '                    _log(home, {"at": _iso(now), "kind": KIND_MOVE, "rule": RULE_VERSION, **{k: v for k, v in mv.items() if k != "usual"}})'),
    ('U11 replay-drops-the-usual', CH, '            out.append({"at": t, "kind": KIND_MOVE, "rule": RULE_VERSION, "through": done, **mv})', '            out.append({"at": t, "kind": KIND_MOVE, "rule": RULE_VERSION, "through": done, **{k: v for k, v in mv.items() if k != "usual"}})'),
    ('U12 start-row-keeps-old-usuals', CH, '            at, usual = clamp(got.get(dial, START.get(dial, 0))), {}', '            at = clamp(got.get(dial, START.get(dial, 0)))'),
    ('Z1 counts-not-capped', CH, '        return min(COUNT_MAX, max(0, int(v))) if not isinstance(v, bool) and v is not None else 0', '        return max(0, int(v)) if not isinstance(v, bool) and v is not None else 0'),
    ('W3 humour-words', CH, '"humour": "how its own work went (the share of its turns that went through clean, against the "\n                          "ones that ran into trouble)",', '"humour": "how its own work went",'),
    ('V6 view-evidence-days', CH, '(two weeks at most)', '(three weeks at most)'),
    ('P9 evidence-reads-the-day-of-its-clock', CH, 'mine = [d for d in ordered if not (clocks[name] and str(d.get("date") or "") <= clocks[name])]', 'mine = [d for d in ordered if not (clocks[name] and str(d.get("date") or "") < clocks[name])]'),
    ('Y12 clock-of-a-stampless-state-ignored', CH, '                and (not stamp or _real_date(r.get("through")) == stamp)):', '                and (_real_date(r.get("through")) == stamp)):'),
    ('Y13 unpin-does-not-restart-the-clocks', CH, 'r.get("kind") not in (KIND_MOVE, KIND_OWNER, KIND_VETO, KIND_UNPIN):', 'r.get("kind") not in (KIND_MOVE, KIND_OWNER, KIND_VETO):'),
    ('Y14 junk-in-by-stops-the-rule', CH, 'isinstance(by, str) and by in DIRECT_WAYS', 'by in DIRECT_WAYS'),
    ('S1 limit-not-kept', CH, '    new = clamp(old + step)\n    if new == old:\n        return None\n    if shift:', '    new = clamp(old + step)\n    if False:\n        return None\n    if shift:'),
    ('S6 silent-step-says-it-compared', CH, '    if shift:                                                # the quiet way back read no day against its usual\n        why +=', '    if True:\n        why +='),
    ('S2 shift-unsigned', CH, '"shift": round(step * abs(shift), 2) + 0.0, "days_read": n,', '"shift": round(abs(shift), 2) + 0.0, "days_read": n,'),
    ('S7 quiet-shift-minus-zero', CH, '"shift": round(step * abs(shift), 2) + 0.0, "days_read": n,', '"shift": round(step * abs(shift), 2), "days_read": n,'),
    ('S3 story-days-swapped', CH, '"days_up": list(more["approved"]), "days_down": list(more["faulted"]),', '"days_up": list(more["faulted"]), "days_down": list(more["approved"]),'),
    ('S4 every-dial-on-directness-rule', CH, '        if dial == "directness":\n            mv = _propose_directness', '        if dial == "directness" or True:\n            mv = _propose_directness'),
    ('S5 directness-on-the-one-number-rule', CH, '        if dial == "directness":\n            mv = _propose_directness', '        if dial == "directness " :\n            mv = _propose_directness'),
    ('W1 every-day-in-full', CH, '        return max(0.0, min(1.0, _answers(rec, name if name in DIRECT_WAYS else "") / float(DIRECT_FULL_ANSWERS)))', '        return 1.0'),
    ('W2 full-answers', CH, 'DIRECT_FULL_ANSWERS = 6', 'DIRECT_FULL_ANSWERS = 12'),
    ('F1 fault-floor', CH, '"faulted": 0.1, "approved": 0.2}', '"faulted": 0.2, "approved": 0.2}'),
    ('F2 approval-floor', CH, '"faulted": 0.1, "approved": 0.2}', '"faulted": 0.1, "approved": 0.1}'),
    ('R1 rule-version-not-bumped', CH, 'RULE_VERSION = 5', 'RULE_VERSION = 4'),
    ('T1 line-says-less-pulls', CH, '                            bits.append(f"{words} lower {span}")', '                            bits.append(f"{words} lower {span}, pulls {\'down\' if DIRECT_WAYS[name] > 0 else \'up\'}")'),
    ('T5 line-shares-to-one-decimal', CH, 'span = f"({v:.0%} of answers vs {mean:.0%})"', 'span = f"({v:.1f} vs {mean:.1f})"'),
    ('T6 thin-note-without-a-reading', CH, 'w = min([_day_weight(day or {}, n, **kw) for n in names if n in got] or [1.0])', 'w = min([_day_weight(day or {}, n, **kw) for n in names] or [1.0])'),
    ('T7 thin-note-only-when-all-thin', CH, 'w = min([_day_weight(day or {}, n, **kw) for n in names if n in got] or [1.0])', 'w = max([_day_weight(day or {}, n, **kw) for n in names if n in got] or [1.0])'),
    ('R2 shift-weighed-by-the-joint-count', CH, 'z = (v - mean) / max(statistics.pstdev(prev), SPREAD_FLOOR[name]) * w(i, name)', 'z = (v - mean) / max(statistics.pstdev(prev), SPREAD_FLOOR[name]) * _day_weight(ordered[i], dial, **kw)'),
    ('R3 fall-days-read-are-its-clear-days', CH, '            shift, n = total[name], len(read[name])\n            why = (f"{n} days read: fewer', '            shift, n = total[name], len(less[name])\n            why = (f"{n} days read: fewer'),
    ('R4 fall-reason-loses-its-words', CH, '    if shift:                                                # the quiet way back read no day against its usual', '    if shift and asking:'),
    ('R5 fall-bar-strict', CH, _FALL, _FALL.replace('total[name] <= -SHIFT_IN', 'total[name] < -SHIFT_IN')),
    ('R6 rise-bar-strict', CH, _ASK, _ASK.replace('over(name) >= need', 'over(name) > need')),
    ('V4 view-drops-the-quiet-weeks', CH, '"judgment falls off again, or when three weeks pass with no more of it than before the step). A dial "', '"judgment falls off again). A dial "'),
    ('V5 view-drops-what-takes-a-setting-back', CH, '"directness comes back from where you set it only on more of the opposite judgment. "', '"directness too. "'),
    ('T2 line-pull-words-swapped', CH, "f\"pulls {'up' if DIRECT_WAYS[name] > 0 else 'down'}\")", "f\"pulls {'down' if DIRECT_WAYS[name] > 0 else 'up'}\")"),
    ('T3 line-drops-the-thin-day', CH, "                if w < 1.0:\n                    parts[-1] += f\" (a thin day: counts {w:.1f})\"\n                continue", "                if False:\n                    parts[-1] += f\" (a thin day: counts {w:.1f})\"\n                continue"),
    ('T4 line-drops-not-enough-days', CH, '                    elif sig.get(name) is not None:', '                    elif False:'),
    ('V1 view-says-joking', CH, '"humour from how my own work goes: each of those days is compared with each of my usual days "', '"humour from how often you joke with me: each of those days is compared with each of my usual days "'),
    ('V2 view-drops-the-two-kinds', CH, '"answers are judged (toward diplomatic when more of a day\'s answers than usual are corrected or "\n           "thumbed down, toward blunt when more are thumbed up; back toward the middle when that kind of "', '"answers are judged (back toward the middle when that kind of "'),
    ('V3 move-words', CH, '"directness": "how its answers were judged (the share of a day\'s answers thumbed up, and the "\n                              "share corrected or thumbed down, each against its own usual)"}', '"directness": "how its answers were judged"}'),
    ('L1 mirror-says-joking', LP, 'listens = "how you talk to me, how my own work goes, how my answers are judged"', 'listens = "how you talk to me; how often you joke with me; how my answers are judged"'),
]
#: module-level lines (constants, tables) run at import: the coverage map names no test for them
_NEW = ["tests/test_4vu_dial_signals.py"]
FORCE: dict = {lab: _NEW for lab in ('A6 min-answers', 'W2 full-answers', 'F1 fault-floor',
                                     'F2 approval-floor', 'R1 rule-version-not-bumped', 'V3 move-words',
                                     'D8 the-two-ways-swapped', 'G5 fade-days', 'W3 humour-words', 'CONTROL known-bad')}
ONLY: dict = {}
PINS = ["tests/test_4vu_dial_signals.py", "tests/test_4ug_character.py", "tests/test_4ve_intent_character.py",
        "tests/test_4vf_replay.py", "tests/test_4uh_personality.py", "tests/test_4up_character_eval.py",
        "tests/test_4uh_warmth.py", "tests/test_4us_mood_visible.py", "tests/test_4uh_loop.py"]
#: the no-op control runs a small fixed set (a timeout over every pin file is counted as a kill)
CONTROL_PINS = ["tests/test_4vu_dial_signals.py", "tests/test_4uh_warmth.py"]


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
            return list(CONTROL_PINS), f"{len(CONTROL_PINS)} control files"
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
