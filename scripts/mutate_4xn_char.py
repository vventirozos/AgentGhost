#!/usr/bin/env python3
r"""§4XN battery — the character's dials under rule 5 (`selfhood/character.py`: `_standing_of`, `_window_standings`,
`_propose`, the tone and work signals in `day_signals`, `_has_said`, `_answers`, `_count`, `daily`'s take-back of
an unlogged move, `replay` outside the lock, `section_text`; `selfhood/days.py`: `_said_row`, `owner_said`,
`fill_said` and the two places that call them).

The real src/ is never mutated: each worker has its OWN copy of src/ OUTSIDE the repo (default
`<repo>/../.battery_4xn_char/w<N>/src`, or `$BATTERY_4XN_DIR`) and the tests of the repo run against it through
PYTHONPATH. A no-op control must SURVIVE, a known-bad control must DIE; every anchor must match exactly once.

    python3 scripts/mutate_4xn_char.py [-jN] [all | new | 4vu | rerun M1 M2 … | check]

`new` = this file's mutants; `4vu` = the list of scripts/mutate_4vu.py (humour's and directness's signals, the
clocks, the owner's word — folded in here so that one run covers the whole rule; that script's own runner shares
its tree cache with every checkout beside this one); `all` = both.
"""
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "/Users/vasilis/Data/AI/.agent.venv/bin/python"
WORK = os.environ.get("BATTERY_4XN_DIR") or os.path.join(os.path.dirname(ROOT), ".battery_4xn_char")
CH = "src/ghost_agent/selfhood/character.py"
DY = "src/ghost_agent/selfhood/days.py"

_PAIR = '            total += min(w, wx) * (1.0 if diff > 0 else -1.0)'
_MARG = '        if round(abs(diff), 9) > STAND_MARGIN:               # 9 places: 0.5 − 0.4 is 0.09999999999999998'
_CARRY = '    carry = [r for r in (read(d) for d in ordered[-STAND_SPAN:]) if r is not None]'
_REC = '    recent = [r for r in carry if not (since and r[0] <= since)][-EVIDENCE_DAYS:]'
_BEFORE = '    before = [r for r in carry if r[0] < first and not (usual_from and r[0] < usual_from)]'
_UFROM = '        if r.get("kind") == KIND_MOVE and r.get("dial") == dial:\n            return _real_date(r.get("evidence_from"))'
_USTART = '        if r.get("kind") == KIND_START:\n            return ""\n        if r.get("kind") == KIND_MOVE and r.get("dial") == dial:'
_UCALL = 'stand, read_on = _window_standings(ordered, dial, since, usual_from=_usual_from(rows, dial))'
_WARMOK = '    if not _sound(rec, WARMTH_COUNTS):\n        return None'
_WORKS = '        works = ("own" not in rec or isinstance(rec["own"], dict)) and _sound(own, WORK_COUNTS)'
_JUDGED = '    if not _sound(rec, JUDGED_COUNTS):\n        faulted = approved = None'
_SOUND = '            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= COUNT_MAX:\n                return False'
_MOMENT = '    except ValueError:\n        return None\n    return _now(t) if 1971 <= t.year <= 9998 else None' 
_AVAIL = '        except OverflowError:                     # the last day of the calendar has no end to be read at\n            return ""' 
_LAST = '            os.replace(tmp, log)\n            # … and the character LAST: its rule version is what says the replay is done (``needs_replay``)\n            state["dials"] = dict(end["dials"])\n            state["changed"] = dict(end["changed"])\n            state["rule"] = RULE_VERSION\n            _write(home, state)\n'
_ARCH = '            _write_rows(root / f"character.log.before-rule{RULE_VERSION}.{stamp_}.jsonl", rows)\n'
_DMOMENT = '    except OverflowError:\n        return None\n    return at if at is not None and 1971 <= at.year <= 9998 else None' 
_DOUBT = '    doubt = doubtful(label, text if isinstance(text, str) else "")\n    if HELD_TASK in (held, doubt):\n        return None\n    if doubt == HELD_SARCASM:\n        held = HELD_SARCASM'
_KEEP = '            keep = path.with_name(f"{path.name}.before-said{SAID_COUNT_VERSION}")\n            if not keep.exists():\n                _write_synced(keep, before)'
_FILLW = '        if filled:\n            # review round 1: the records as they were'
_SYNC = '        f.write(text)\n        f.flush()\n        os.fsync(f.fileno())' 
_MINE = '        mine = [(x, wx) for _d, x, wx, scale in before if scale == on][-STAND_USUAL_DAYS:]\n        if len(mine) < STAND_MIN_DAYS:\n            continue' 
_READ = '            return None if v is None else (str(d.get("date") or ""), float(v), _day_weight(d, dial),' 
_SINCE = '        since = _real_date((state.get("changed") or {}).get(dial)) or _last_change(rows, dial)\n        stand, read_on'
_SHIFT = '        shift = sum(stand.values()) / math.sqrt(len(stand))'
_BAR = '        if new == old or abs(shift) < SHIFT_STEP:'
_UP = '        up = [date for date, u in stand.items() if u >= STAND_CLEAR]'
_DOWN = '        down = [date for date, u in stand.items() if u <= -STAND_CLEAR]'
_EASE = '    ease = _count(own, "clean_turns") / work if work >= WORK_MIN_TURNS else None'
_TONE = '        read, upbeat, unhappy = _said(rec)\n        warm = (upbeat - unhappy) / read if read >= WARMTH_MIN_MSGS and max(upbeat, unhappy) <= read else None' 
_HAS = '    return (_whole(rec, "said_version") and _count(rec, "said_version") > 0\n            and _whole(rec, "said_read") and _count(rec, "said_read") > 0)'
_SIG_IF = '    if _has_said(rec):\n        read, upbeat, unhappy = _said(rec)'
_SCALE_IF = '    if _has_said(rec):\n        # §4XN: a day with the counts of how its messages sounded — whatever the intent switch says'
_SCALE = '        return {"warmth": f"{SCALE_TONE}/{_count(rec, \'said_version\')}", "humour": "", "directness": direct}'
_WTONE = '        if base == SCALE_TONE:\n            return max(0.0, min(1.0, _said(rec)[0] / float(INTENT_FULL_MSGS)))'
_WHUM = '    return max(0.0, min(1.0, (_count(own, "clean_turns") + _count(own, "trouble")) / float(WORK_FULL_TURNS)))'
_CNT = 'counted = max(_count(rec, "msgs_rated"), _count(rec, "said_read") if _has_said(rec) else 0,'
_HASINT = '    rows, read = _count(rec, "talk_readable"), _count(rec, "talk_read")     # §4XN: capped (10**400 raised here)'
_RTRY = '        try:\n            got, on_scale = day_signals(d, **kw), signal_scales(d, **kw)\n        except Exception:  # noqa: BLE001 — a damaged record says nothing; the days around it are read'
_RMIN = '            if len(base) < (STAND_MIN_DAYS if name in STANDING else BASE_MIN):'
_RZ = '                z = _standing_of(v, w(i, name), [(sig[k][name], w(k, name)) for k in base])\n                clear = abs(z) >= STAND_CLEAR'
_RECENT = '    recent = ordered[-(EVIDENCE_DAYS + BASE_DAYS):]'
_LOST = '            if lost:\n                # §4XN: a move without its row'
_BACK = '                    state["dials"][dial] = was[dial][0]\n                    if was[dial][1]:\n                        state["changed"][dial] = was[dial][1]\n                    else:\n                        state["changed"].pop(dial, None)'
_LOSTC = '                    lost.append(mv["dial"])\n                    continue'
_PATH = '        new_rows, end = replay_path(rows, days, state["daily_through"])      # no lock held'
_CHK = '            if load(home) != state or log_rows(home) != rows:\n                continue                                     # changed while the path was worked out: again'
_SEC = '    return f"{HEADER}\\n{liked}\\n\\n" if liked else ""'
_WORDS_ALL = '    if said and names and all(x == SCALE_TONE for x in names):'
_WORDS_MIX = '    if said and len(rest) < len(names):\n        return f"{said}, and on the days recorded before that was counted, {old}"'
_PL2 = '                    parts.append(f"{dial} {\'higher\' if pull > 0 else \'lower\'} ({v:.2f} vs {mean:.2f}), "'
_PLN = '                parts.append(f"{dial} {sig[dial]:.2f}, not enough days yet to compare (needs {STAND_MIN_DAYS})")'
_WHY = '                            f"{downs} the other way), in {signal_words(dial, read_on)}"),'
_UPS = '        ups, downs = (len(up), len(down)) if step > 0 else (len(down), len(up))'
_OUT = '                    "days_up": up, "days_down": down, "shift": round(shift, 2), "days_read": len(stand),' 
# days.py
_UNH = '    unhappy = cold or (label == "negative" and not felt(M.SENTIMENT_UNHAPPY))'
_UPB = ('    upbeat = held != HELD_SARCASM and str(r.get("intent_held") or "") != HELD_SARCASM and (\n'
        '        (feeling and (label == "positive" or felt(WARM_EMOTIONS)))\n'
        '        or (thanked and (felt(("gratitude",)) or M.has_praise(text))))')
_ROWOK = '    if not isinstance(r, dict) or r.get("label") not in _READABLE:\n        return None\n    held = str(r.get("held") or "")' 
_FELT = ('        return emo is not None and any(isinstance(emo.get(k), (int, float)) and not isinstance(emo.get(k), bool)\n'
         '                                       and emo[k] >= EMOTION_COUNT_MIN for k in names)')
_DAYIS = '            if at is None or M.mood_day(at, tz=tz) != day:\n                continue\n            got = _said_row(r)'
_ADD = '            out["said_read"] += 1\n            out["said_upbeat"] += 1 if got[0] else 0\n            out["said_unhappy"] += 1 if got[1] else 0'
_ROT = ('    return (read_jsonl_rows(path.with_name(path.name + ".1"), what="sentiment journal")\n'
        '            + read_jsonl_rows(path, what="sentiment journal"))\n\n\ndef fill_said')
_WANT = '                and not (_is_int(r.get("said_version")) and r.get("said_version") == SAID_COUNT_VERSION)]' 
_FIRST = '            if day <= first:\n                continue\n            r.update(owner_said(home, day, tz=tz, rows=rows))'
_FILLCALL = '            fill_said(home, tz=tz, now=now)'
_BUILD = '    rec.update(owner_said(home, day, tz=tz))            # §4XN: how the messages sounded (what warmth reads)'

MUT = [
    ('CONTROL no-op', CH, 'def _standing_of(v: float, w: float, usual: List[Tuple[float, float]]) -> float:', 'def _standing_of(v: float, w: float, usual: List[Tuple[float, float]]) -> float:  # no-op'),
    ('CONTROL known-bad', CH, _SHIFT, '        shift = 0.0'),
    # ── a day's standing ──
    ('ST1 margin-doubled', CH, 'STAND_MARGIN = 0.1', 'STAND_MARGIN = 0.2'),
    ('ST2 margin-halved', CH, 'STAND_MARGIN = 0.1', 'STAND_MARGIN = 0.05'),
    ('ST3 margin-none', CH, 'STAND_MARGIN = 0.1', 'STAND_MARGIN = 0.0'),
    ('ST4 a-tenth-is-clear', CH, _MARG, _MARG.replace('> STAND_MARGIN', '>= STAND_MARGIN')),
    ('ST5 float-noise-read-as-a-difference', CH, _MARG, _MARG.replace('round(abs(diff), 9)', 'abs(diff)')),
    ('ST6 own-weight-only', CH, _PAIR, _PAIR.replace('min(w, wx)', 'w')),
    ('ST7 usual-days-weight-only', CH, _PAIR, _PAIR.replace('min(w, wx)', 'wx')),
    ('ST8 the-thicker-day-counts', CH, _PAIR, _PAIR.replace('min(w, wx)', 'max(w, wx)')),
    ('ST9 unweighted', CH, _PAIR, _PAIR.replace('min(w, wx)', '1.0')),
    ('ST10 better-read-as-worse', CH, _PAIR, _PAIR.replace('(1.0 if diff > 0 else -1.0)', '(-1.0 if diff > 0 else 1.0)')),
    ('ST11 only-better-counts', CH, _PAIR, _PAIR.replace('(1.0 if diff > 0 else -1.0)', '(1.0 if diff > 0 else 0.0)')),
    ('ST12 only-worse-counts', CH, _PAIR, _PAIR.replace('(1.0 if diff > 0 else -1.0)', '(0.0 if diff > 0 else -1.0)')),
    ('ST13 over-the-days-that-differ', CH, '    return total / len(usual)\n', '    return total / max(1, sum(1 for x, _wx in usual if round(abs(v - x), 9) > STAND_MARGIN))\n'),
    ('ST14 not-divided', CH, '    return total / len(usual)\n', '    return total\n'),
    ('ST15 no-usual-raises', CH, '    if not usual:\n        return 0.0\n    total = 0.0', '    total = 0.0'),
    # ── the evidence and its usual days ──
    ('WN1 usual-includes-the-evidence', CH, _BEFORE, _BEFORE.replace('r[0] < first and ', '')),
    ('WN2 usual-of-eighteen-weeks', CH, 'STAND_USUAL_DAYS = 63', 'STAND_USUAL_DAYS = 126'),
    ('WN3 usual-of-three-weeks', CH, 'STAND_USUAL_DAYS = 63', 'STAND_USUAL_DAYS = 21'),
    ('WN4 usual-one-day-short', CH, _MINE, _MINE.replace('[-STAND_USUAL_DAYS:]', '[-(STAND_USUAL_DAYS - 1):]')),
    ('WN4b usual-the-oldest-days', CH, _MINE, _MINE.replace('[-STAND_USUAL_DAYS:]', '[:STAND_USUAL_DAYS]')),
    ('WN5 usual-includes-the-first-evidence-day', CH, _BEFORE, _BEFORE.replace('r[0] < first', 'r[0] <= first')),
    ('WN6 evidence-includes-the-day-of-the-change', CH, _REC, _REC.replace('r[0] <= since)]', 'r[0] < since)]')),
    ('WN7 evidence-ignores-the-change', CH, _REC, _REC.replace('if not (since and r[0] <= since)]', 'if True]')),
    ('WN8 evidence-of-four-weeks', CH, _REC, _REC.replace('[-EVIDENCE_DAYS:]', '[-2 * EVIDENCE_DAYS:]')),
    ('WN9 evidence-of-one-week', CH, _REC, _REC.replace('[-EVIDENCE_DAYS:]', '[-EVIDENCE_DAYS // 2:]')),
    ('WN9b evidence-counts-records', CH, _CARRY + '\n' + _REC, '    carry = [r for r in (read(d) for d in ordered[-STAND_SPAN:]) if r is not None]\n    _tail = {str(d.get("date") or "") for d in ordered[-EVIDENCE_DAYS:]}\n    recent = [r for r in carry if r[0] in _tail and not (since and r[0] <= since)]'),
    ('WN9c usual-counts-records', CH, _BEFORE, '    _recs = [str(d.get("date") or "") for d in ordered]\n    _lo = _recs[max(0, _recs.index(first) - BASE_DAYS)] if first in _recs else ""\n    before = [r for r in carry if _lo <= r[0] < first and not (usual_from and r[0] < usual_from)]'),
    ('WN10 scales-mixed', CH, _MINE, _MINE.replace('if scale == on]', 'if True]')),
    ('WN14 evidence-days-in-full', CH, _READ, _READ.replace('_day_weight(d, dial)', '1.0')),
    ('WN15 a-day-without-a-number-is-zero', CH, _READ, _READ.replace('return None if v is None else (str(d.get("date") or ""), float(v),', 'return (str(d.get("date") or ""), float(v or 0.0),')),
    ('WN18 span-one-record-short', CH, _CARRY, _CARRY.replace('ordered[-STAND_SPAN:]', 'ordered[-(STAND_SPAN - 1):]')),
    ('WN19 span-of-the-whole-file', CH, _CARRY, _CARRY.replace('ordered[-STAND_SPAN:]', 'ordered')),
    ('WN20 span-of-five-weeks', CH, 'STAND_SPAN = 150', 'STAND_SPAN = 35'),
    ('UF1 usual-not-cut-after-a-step', CH, _UCALL, 'stand, read_on = _window_standings(ordered, dial, since)'),
    ('UF2 usual-cut-ignored', CH, _BEFORE, _BEFORE.replace(' and not (usual_from and r[0] < usual_from)', '')),
    ('UF3 usual-cut-drops-its-own-day', CH, _BEFORE, _BEFORE.replace('r[0] < usual_from)', 'r[0] <= usual_from)')),
    ('UF4 usual-cut-from-any-dials-step', CH, _UFROM, _UFROM.replace(' and r.get("dial") == dial', '')),
    ('UF5 usual-cut-survives-a-reset', CH, _USTART, _USTART.replace('        if r.get("kind") == KIND_START:\n            return ""\n', '')),
    ('UF6 usual-cut-from-the-owners-setting', CH, _UFROM, _UFROM.replace('r.get("kind") == KIND_MOVE', 'r.get("kind") in (KIND_MOVE, KIND_OWNER)')),
    ('UF7 usual-cut-any-text', CH, _UFROM, _UFROM.replace('_real_date(r.get("evidence_from"))', 'str(r.get("evidence_from") or "")')),
    ('UF8 usual-cut-from-the-first-step', CH, '    for r in reversed(rows or []):\n        if r.get("kind") == KIND_START:', '    for r in (rows or []):\n        if r.get("kind") == KIND_START:'),
    ('UF9 step-does-not-say-its-first-day', CH, '                    "evidence_from": min(stand)})', '                    })'),
    ('UF10 step-says-its-last-day', CH, '"evidence_from": min(stand)})', '"evidence_from": max(stand)})'),
    ('DM1 damaged-warmth-count-believed', CH, _WARMOK, '    pass'),
    ('DM2 damaged-work-count-believed', CH, _WORKS, _WORKS.replace(' and _sound(own, WORK_COUNTS)', '')),
    ('DM3 work-that-is-no-dict-read', CH, _WORKS, '        works = _sound(own, WORK_COUNTS)'),
    ('DM4 damaged-judged-count-believed', CH, _JUDGED, '    pass'),
    ('DM5 true-is-a-count', CH, _SOUND, _SOUND.replace('isinstance(v, bool) or ', '')),
    ('DM6 a-float-is-a-count', CH, _SOUND, _SOUND.replace('not isinstance(v, int) or ', 'not isinstance(v, (int, float)) or ')),
    ('DM7 a-negative-is-a-count', CH, _SOUND, _SOUND.replace('not 0 <= v <= COUNT_MAX', 'not v <= COUNT_MAX')),
    ('DM8 over-the-cap-is-a-count', CH, _SOUND, _SOUND.replace('not 0 <= v <= COUNT_MAX', 'not 0 <= v')),
    ('DM9 the-cap-is-damaged', CH, _SOUND, _SOUND.replace('0 <= v <= COUNT_MAX', '0 <= v < COUNT_MAX')),
    ('DM10 zero-is-damaged', CH, _SOUND, _SOUND.replace('0 <= v <= COUNT_MAX', '0 < v <= COUNT_MAX')),
    ('DM11 an-absent-count-is-damaged', CH, '        if key in rec:\n            v = rec[key]', '        if True:\n            v = rec.get(key)'),
    ('DM12 a-non-record-is-sound', CH, '    if not isinstance(rec, dict):\n        return False\n    for key in keys:', '    if not isinstance(rec, dict):\n        return True\n    for key in keys:'),
    ('DM13 more-upbeat-than-read-believed', CH, _TONE, _TONE.replace(' and max(upbeat, unhappy) <= read', '')),
    ('DM14 sides-bounded-together', CH, _TONE, _TONE.replace('max(upbeat, unhappy) <= read', 'upbeat + unhappy <= read')),
    ('DM15 only-the-upbeat-side-bounded', CH, _TONE, _TONE.replace('max(upbeat, unhappy) <= read', 'upbeat <= read')),
    ('DM16 said-read-not-a-warmth-count', CH, 'WARMTH_COUNTS = ("said_version", "said_read", "said_upbeat", "said_unhappy", "talk_read", "talk_emotions",', 'WARMTH_COUNTS = ("said_version", "said_upbeat", "said_unhappy", "talk_read", "talk_emotions",'),
    ('DM17 corrections-not-a-judged-count', CH, 'JUDGED_COUNTS = ("thumbs_up", "thumbs_down", "corrections", "msgs_rated", "said_version", "said_read")', 'JUDGED_COUNTS = ("thumbs_up", "thumbs_down", "msgs_rated", "said_version", "said_read")'),
    ('DM18 trouble-not-a-work-count', CH, 'WORK_COUNTS = ("clean_turns", "trouble")', 'WORK_COUNTS = ("clean_turns",)'),
    ('SM1 edge-stamp-is-a-moment', CH, _MOMENT, _MOMENT.replace('return _now(t) if 1971 <= t.year <= 9998 else None', 'return _now(t)')),
    ('SM2 year-one-is-a-moment', CH, _MOMENT, _MOMENT.replace('1971 <= t.year <= 9998', 't.year <= 9998')),
    ('SM3 year-9999-is-a-moment', CH, _MOMENT, _MOMENT.replace('1971 <= t.year <= 9998', '1971 <= t.year')),
    ('SM4 1971-is-no-moment', CH, _MOMENT, _MOMENT.replace('1971 <= t.year', '1971 < t.year')),
    ('SM5 9998-is-no-moment', CH, _MOMENT, _MOMENT.replace('t.year <= 9998', 't.year < 9998')),
    ('SM6 the-last-day-of-the-calendar-raises', CH, _AVAIL, _AVAIL.replace('except OverflowError:', 'except ZeroDivisionError:')),
    ('SM7 stamp-without-a-zone-is-no-moment', CH, _MOMENT, _MOMENT.replace('return _now(t) if', 'return t if')),
    ('RO1 character-written-first', CH, _ARCH, '            state["dials"] = dict(end["dials"])\n            state["changed"] = dict(end["changed"])\n            state["rule"] = RULE_VERSION\n            _write(home, state)\n' + _ARCH),
    ('RO2 character-written-before-the-rename', CH, _LAST, '            state["dials"] = dict(end["dials"])\n            state["changed"] = dict(end["changed"])\n            state["rule"] = RULE_VERSION\n            _write(home, state)\n            os.replace(tmp, log)\n'),
    ('RO3 version-not-written', CH, _LAST, _LAST.replace('            state["rule"] = RULE_VERSION\n', '')),
    ('WN11 five-usual-days-enough', CH, 'STAND_MIN_DAYS = 10', 'STAND_MIN_DAYS = 5'),
    ('WN12 nine-usual-days-enough', CH, _MINE, _MINE.replace('< STAND_MIN_DAYS', '< STAND_MIN_DAYS - 1')),
    ('WN13 ten-usual-days-not-enough', CH, _MINE, _MINE.replace('< STAND_MIN_DAYS', '<= STAND_MIN_DAYS')),
    ('WN16 damaged-record-raises', CH, '        except Exception:  # noqa: BLE001 — a damaged record says nothing; the days around it are read\n            return None', '        except ZeroDivisionError:\n            return None'),
    ('WN17 no-standing-day-reads-zero', CH, _MINE, _MINE.replace('            continue', '            mine = []')),
    # ── the step ──
    ('PR1 bar-lower', CH, 'SHIFT_STEP = 2.0', 'SHIFT_STEP = 1.7'),
    ('PR2 bar-higher', CH, 'SHIFT_STEP = 2.0', 'SHIFT_STEP = 2.1'),
    ('PR3 bar-strict', CH, _BAR, _BAR.replace('< SHIFT_STEP', '<= SHIFT_STEP')),
    ('PR4 lower-bar-toward-zero', CH, _BAR, _BAR.replace('< SHIFT_STEP', '< (SHIFT_IN if abs(new) < abs(old) else SHIFT_STEP)')),
    ('PR5 lower-bar-upward', CH, _BAR, _BAR.replace('< SHIFT_STEP', '< (SHIFT_IN if step > 0 else SHIFT_STEP)')),
    ('PR6 lower-bar-downward', CH, _BAR, _BAR.replace('< SHIFT_STEP', '< (SHIFT_IN if step < 0 else SHIFT_STEP)')),
    ('PR7 limit-not-kept', CH, _BAR, _BAR.replace('new == old or ', '')),
    ('PR8 mean-not-root', CH, _SHIFT, _SHIFT.replace('math.sqrt(len(stand))', 'len(stand)')),
    ('PR9 sum-not-root', CH, _SHIFT, _SHIFT.replace(' / math.sqrt(len(stand))', '')),
    ('PR10 root-of-the-window', CH, _SHIFT, _SHIFT.replace('math.sqrt(len(stand))', 'math.sqrt(EVIDENCE_DAYS)')),
    ('PR11 step-the-wrong-way', CH, '        step = 1 if shift > 0 else -1\n        old = clamp(state["dials"].get(dial, 0))', '        step = -1 if shift > 0 else 1\n        old = clamp(state["dials"].get(dial, 0))'),
    ('PR12 change-stamp-ignored', CH, _SINCE, _SINCE.replace('_real_date((state.get("changed") or {}).get(dial)) or _last_change(rows, dial)', '_last_change(rows, dial)')),
    ('PR13 log-not-asked-for-the-change', CH, _SINCE, _SINCE.replace(' or _last_change(rows, dial)', '')),
    ('PR14 no-evidence-clock', CH, _SINCE, _SINCE.replace('_real_date((state.get("changed") or {}).get(dial)) or _last_change(rows, dial)', '""')),
    ('PR15 clear-days-any-lean', CH, _UP, _UP.replace('u >= STAND_CLEAR', 'u > 0')),
    ('PR16 clear-days-strict', CH, _UP, _UP.replace('u >= STAND_CLEAR', 'u > STAND_CLEAR')),
    ('PR17 clear-down-any-lean', CH, _DOWN, _DOWN.replace('u <= -STAND_CLEAR', 'u < 0')),
    ('PR18 clear-level', CH, 'STAND_CLEAR = 0.5', 'STAND_CLEAR = 0.4'),
    ('PR19 story-days-swapped', CH, _OUT, _OUT.replace('"days_up": up, "days_down": down', '"days_up": down, "days_down": up')),
    ('PR20 shift-unsigned', CH, _OUT, _OUT.replace('round(shift, 2)', 'round(abs(shift), 2)')),
    ('PR21 days-read-is-the-window', CH, _OUT, _OUT.replace('"days_read": len(stand)', '"days_read": EVIDENCE_DAYS')),
    ('PR22 reason-counts-not-turned', CH, _UPS, '        ups, downs = len(up), len(down)'),
    ('PR23 reason-names-the-old-words', CH, _WHY, _WHY.replace('signal_words(dial, read_on)', 'SIGNAL_WORDS[dial]')),
    ('PR24 the-rule-reads-the-whole-file', CH, _RECENT, '    recent = ordered'),
    ('PR25 directness-loses-its-usual-days', CH, _RECENT, '    recent = ordered[-EVIDENCE_DAYS:]'),
    ('PR26 pin-ignored', CH, '        if dial in state.get("pins", []) or dial in RULE_HELD:\n            continue\n        if dial == "directness":', '        if dial in RULE_HELD:\n            continue\n        if dial == "directness":'),
    # ── humour: the clean share ──
    ('HU1 the-old-score', CH, _EASE, _EASE.replace('_count(own, "clean_turns") / work', '(_count(own, "clean_turns") - 2 * _count(own, "trouble")) / work')),
    ('HU2 pride-and-relief-counted', CH, _EASE, _EASE.replace('_count(own, "clean_turns") / work', '(_count(own, "clean_turns") + _count(_sub(rec, "shades"), "proud") + _count(_sub(rec, "shades"), "relieved")) / work')),
    ('HU3 trouble-share', CH, _EASE, _EASE.replace('_count(own, "clean_turns") / work', '_count(own, "trouble") / work')),
    ('HU4 two-turns-say-something', CH, _EASE, _EASE.replace('work >= WORK_MIN_TURNS', 'work >= 2')),
    ('HU5 three-turns-say-nothing', CH, _EASE, _EASE.replace('work >= WORK_MIN_TURNS', 'work > WORK_MIN_TURNS')),
    ('HU6 full-from-ten-turns', CH, 'WORK_FULL_TURNS = 5', 'WORK_FULL_TURNS = 10'),
    ('HU7 full-from-three-turns', CH, 'WORK_FULL_TURNS = 5', 'WORK_FULL_TURNS = 3'),
    ('HU8 every-work-day-in-full', CH, _WHUM, '    return 1.0'),
    ('HU9 weight-from-clean-turns', CH, _WHUM, _WHUM.replace(' + _count(own, "trouble")', '')),
    # ── warmth: the tone ──
    ('TN1 upbeat-share-only', CH, _TONE, _TONE.replace('(upbeat - unhappy) / read', 'upbeat / read')),
    ('TN2 unhappy-counts-twice', CH, _TONE, _TONE.replace('(upbeat - unhappy) / read', '(upbeat - 2 * unhappy) / read')),
    ('TN3 a-count-not-a-share', CH, _TONE, _TONE.replace('(upbeat - unhappy) / read', 'float(upbeat - unhappy)')),
    ('TN4 two-messages-say-something', CH, _TONE, _TONE.replace('read >= WARMTH_MIN_MSGS', 'read >= 2')),
    ('TN5 three-messages-say-nothing', CH, _TONE, _TONE.replace('read >= WARMTH_MIN_MSGS', 'read > WARMTH_MIN_MSGS')),
    ('TN6 nothing-read-is-a-cold-day', CH, _HAS, _HAS.replace('\n            and _whole(rec, "said_read") and _count(rec, "said_read") > 0)', ')')),
    ('TN7 version-zero-is-a-count', CH, _HAS, _HAS.replace(' and _count(rec, "said_version") > 0', '')),
    ('TN8 version-need-not-be-whole', CH, _HAS, _HAS.replace('_whole(rec, "said_version") and ', '')),
    ('TN9 read-need-not-be-whole', CH, _HAS, _HAS.replace('_whole(rec, "said_read") and ', '')),
    ('TN11 intent-scale-first', CH, _SIG_IF, _SIG_IF.replace('if _has_said(rec):', 'if _has_said(rec) and not (_intent_on(intent) and _has_intent(rec)):')),
    ('TN12 intent-scale-name-first', CH, _SCALE_IF, _SCALE_IF.replace('if _has_said(rec):', 'if _has_said(rec) and not (_intent_on(intent) and _has_intent(rec)):')),
    ('TN13 scale-name-without-its-version', CH, _SCALE, _SCALE.replace('f"{SCALE_TONE}/{_count(rec, \'said_version\')}"', 'SCALE_TONE')),
    ('TN14 tone-day-in-full', CH, _WTONE, _WTONE.replace('max(0.0, min(1.0, _said(rec)[0] / float(INTENT_FULL_MSGS)))', '1.0')),
    ('TN15 tone-weight-from-the-upbeat', CH, _WTONE, _WTONE.replace('_said(rec)[0]', '_said(rec)[1]')),
    ('TN16 tone-words-on-any-tone-day', CH, _WORDS_ALL, _WORDS_ALL.replace('all(', 'any(')),
    ('TN17 mixed-days-not-said', CH, _WORDS_MIX, _WORDS_MIX.replace('if said and len(rest) < len(names):', 'if False:')),
    ('TN18 tone-words', CH, '"how the owner\'s messages to it sounded (upbeat, warm or thankful ones against "', '"how the owner\'s messages sounded (upbeat ones against "'),
    # ── directness's answers ──
    ('AN1 tone-messages-not-answers', CH, _CNT, _CNT.replace('_count(rec, "said_read") if _has_said(rec) else 0,', '0,')),
    ('AN2 any-said-read-counts', CH, _CNT, _CNT.replace('_count(rec, "said_read") if _has_said(rec) else 0,', '_count(rec, "said_read"),')),
    ('AN3 tone-messages-only', CH, _CNT, _CNT.replace('max(_count(rec, "msgs_rated"), ', 'max(')),
    # ── the one reader of a count ──
    ('CT1 talk-readable-read-bare', CH, _HASINT, '    rows, read = rec.get("talk_readable"), _count(rec, "talk_read")'),
    ('CT2 cap', CH, 'COUNT_MAX = 10 ** 6', 'COUNT_MAX = 10 ** 9'),
    ('CT3 negative-counts', CH, '        return min(COUNT_MAX, max(0, int(v))) if not isinstance(v, bool) and v is not None else 0', '        return min(COUNT_MAX, int(v)) if not isinstance(v, bool) and v is not None else 0'),
    ('CT4 true-is-one', CH, '        return min(COUNT_MAX, max(0, int(v))) if not isinstance(v, bool) and v is not None else 0', '        return min(COUNT_MAX, max(0, int(v))) if v is not None else 0'),
    ('CT5 a-damaged-record-stops-the-readings', CH, _RTRY, _RTRY.replace('except Exception:', 'except ZeroDivisionError:')),
    ('CT6 non-dict-record-raises-in-count', CH, '    except (TypeError, ValueError, AttributeError, OverflowError):\n        return 0', '    except (TypeError, ValueError, OverflowError):\n        return 0'),
    ('CT7 sub-of-a-non-record-raises', CH, '        v = rec.get(key)\n    except AttributeError:\n        return {}', '        v = rec.get(key)\n    except KeyError:\n        return {}'),
    ('CT8 a-list-for-own-is-read', CH, '    return v if isinstance(v, dict) else {}', '    return v'),
    # ── the log line ──
    ('RD1 standing-shown-from-five-days', CH, _RMIN, '            if len(base) < BASE_MIN:'),
    ('RD2 directness-needs-ten-days', CH, _RMIN, '            if len(base) < STAND_MIN_DAYS:'),
    ('RD3 shown-standing-unweighted', CH, _RZ, _RZ.replace('w(i, name), [(sig[k][name], w(k, name)) for k in base]', '1.0, [(sig[k][name], 1.0) for k in base]')),
    ('RD4 shown-clear-strict', CH, _RZ, _RZ.replace('abs(z) >= STAND_CLEAR', 'abs(z) > STAND_CLEAR')),
    ('RD5 line-one-decimal', CH, _PL2, _PL2.replace('({v:.2f} vs {mean:.2f})', '({v:.1f} vs {mean:.1f})')),
    ('RD6 line-names-five-days', CH, _PLN, _PLN.replace('{STAND_MIN_DAYS}', '{BASE_MIN}')),
    # ── an unlogged move ──
    ('LG1 unlogged-move-stands', CH, _LOST, _LOST.replace('if lost:', 'if False:')),
    ('LG2 unlogged-move-still-said', CH, _LOSTC, '                    lost.append(mv["dial"])'),
    ('LG3 taken-back-to-zero', CH, _BACK, _BACK.replace('state["dials"][dial] = was[dial][0]', 'state["dials"][dial] = 0')),
    ('LG4 older-clock-lost', CH, _BACK, _BACK.replace('                    if was[dial][1]:\n                        state["changed"][dial] = was[dial][1]\n                    else:\n                        state["changed"].pop(dial, None)', '                    state["changed"].pop(dial, None)')),
    ('LG5 evidence-used-up-anyway', CH, _BACK, _BACK.replace('                    else:\n                        state["changed"].pop(dial, None)', '')),
    ('LG6 every-move-taken-back', CH, '                for dial in lost:\n                    state["dials"][dial] = was[dial][0]', '                for dial in was:\n                    state["dials"][dial] = was[dial][0]'),
    ('LG7 take-back-not-written', CH, '                        state["changed"].pop(dial, None)\n                _write(home, state)', '                        state["changed"].pop(dial, None)'),
    # ── the replay ──
    ('RP1 path-worked-out-under-the-lock', CH, _PATH, '        with _LOCK:\n            new_rows, end = replay_path(rows, days, state["daily_through"])'),
    ('RP2 no-second-look', CH, _CHK, _CHK.replace('if load(home) != state or log_rows(home) != rows:', 'if False:')),
    ('RP3 second-look-at-the-state-only', CH, _CHK, _CHK.replace('load(home) != state or log_rows(home) != rows', 'load(home) != state')),
    ('RP4 second-look-at-the-log-only', CH, _CHK, _CHK.replace('load(home) != state or log_rows(home) != rows', 'log_rows(home) != rows')),
    ('RP5 one-try', CH, 'REPLAY_TRIES = 3', 'REPLAY_TRIES = 1'),
    ('RP6 many-tries', CH, 'REPLAY_TRIES = 3', 'REPLAY_TRIES = 30'),
    ('RP7 gives-up-silently', CH, '    raise RuntimeError("the character kept changing while its path was worked out again")', '    return ""'),
    # (RP8, a second "still needs a replay?" gate inside the lock: unreachable — a replay that does not finish
    # raises and ``daily`` ends there — and removed from the code)
    ('RP8 a-failed-replay-does-not-end-the-run', CH, '        if needs_replay(state, log_rows(home)):\n            replay(home, days, now=now)', '        if needs_replay(state, log_rows(home)):\n            try:\n                replay(home, days, now=now)\n            except Exception:\n                pass'),
    ('RP9 daily-does-not-replay', CH, '        if needs_replay(state, log_rows(home)):\n            replay(home, days, now=now)', '        if False:\n            replay(home, days, now=now)'),
    # ── the tastes line ──
    ('SC1 tastes-line-dropped-at-zero', CH, _SEC, '    return ""'),
    ('SC2 header-without-a-line', CH, _SEC, '    return f"{HEADER}\\n{liked}\\n\\n"'),
    ('SC3 line-without-its-header', CH, _SEC, '    return f"{liked}\\n\\n" if liked else ""'),
    # ── days.py: how one message sounded ──
    ('SR1 annoyance-not-unhappy', DY, _UNH, _UNH.replace('cold or (', '(')),
    ('SR2 negative-label-not-unhappy', DY, _UNH, '    unhappy = cold'),
    ('SR3 bad-news-is-unhappy', DY, _UNH, _UNH.replace(' and not felt(M.SENTIMENT_UNHAPPY)', '')),
    # (SR4, "annoyance excuses too": equivalent — with an annoyed emotion felt the row is unhappy by the first
    # clause; the code now says it the short way)
    ('SR4 warm-feeling-excuses-a-negative-tone', DY, _UNH, _UNH.replace('M.SENTIMENT_UNHAPPY', 'M.SENTIMENT_UNHAPPY | M.SENTIMENT_WARM')),
    ('SR5 any-label-unhappy', DY, _UNH, _UNH.replace('label == "negative" and ', '')),
    ('SR6 held-sarcasm-upbeat', DY, _UPB, _UPB.replace('held != HELD_SARCASM and ', '')),
    ('SR7 intent-held-sarcasm-upbeat', DY, _UPB, _UPB.replace('str(r.get("intent_held") or "") != HELD_SARCASM and ', '')),
    ('SR8 positive-label-not-upbeat', DY, _UPB, _UPB.replace('(label == "positive" or felt(WARM_EMOTIONS))', 'felt(WARM_EMOTIONS)')),
    ('SR9 warm-emotion-not-upbeat', DY, _UPB, _UPB.replace('(label == "positive" or felt(WARM_EMOTIONS))', 'label == "positive"')),
    ('SR10 feeling-route-ignored', DY, _UPB, _UPB.replace('(feeling and (', '((')),
    ('SR11 thanks-route-ignored', DY, _UPB, _UPB.replace('or (thanked and (', 'or ((')),
    ('SR12 gratitude-not-thanks', DY, _UPB, _UPB.replace('(felt(("gratitude",)) or M.has_praise(text))', 'M.has_praise(text)')),
    ('SR13 praise-words-not-thanks', DY, _UPB, _UPB.replace('(felt(("gratitude",)) or M.has_praise(text))', 'felt(("gratitude",))')),
    ('SR14 thanks-never-upbeat', DY, _UPB, _UPB.replace('\n        or (thanked and (felt(("gratitude",)) or M.has_praise(text))))', ')')),
    ('SR15 unread-label-read', DY, _ROWOK, _ROWOK.replace(' or r.get("label") not in _READABLE', '')),
    ('SR17 true-is-an-emotion', DY, _FELT, _FELT.replace(' and not isinstance(emo.get(k), bool)', '')),
    ('SR18 emotion-level-strict', DY, _FELT, _FELT.replace('emo[k] >= EMOTION_COUNT_MIN', 'emo[k] > EMOTION_COUNT_MIN + 0.02')),
    ('SR19 any-emotion-level', DY, _FELT, _FELT.replace('emo[k] >= EMOTION_COUNT_MIN', 'emo[k] >= 0')),
    # ── days.py: the day's counts ──
    ('OS1 every-days-rows', DY, _DAYIS, _DAYIS.replace('if at is None or M.mood_day(at, tz=tz) != day:', 'if at is None:')),
    ('OS2 undated-rows-counted', DY, _DAYIS, _DAYIS.replace('if at is None or M.mood_day(at, tz=tz) != day:', 'if at is not None and M.mood_day(at, tz=tz) != day:')),
    ('OS3 read-not-counted', DY, _ADD, _ADD.replace('out["said_read"] += 1\n', 'out["said_read"] = 1\n')),
    ('OS4 sides-swapped', DY, _ADD, _ADD.replace('1 if got[0] else 0', '1 if got[1] else 0').replace('out["said_unhappy"] += 1 if got[1] else 0', 'out["said_unhappy"] += 1 if got[0] else 0')),
    ('OS5 upbeat-not-counted', DY, _ADD, _ADD.replace('            out["said_upbeat"] += 1 if got[0] else 0\n', '')),
    ('OS6 unhappy-not-counted', DY, _ADD, _ADD.replace('\n            out["said_unhappy"] += 1 if got[1] else 0', '')),
    ('OS7 rotated-journal-not-read', DY, _ROT, _ROT.replace('(read_jsonl_rows(path.with_name(path.name + ".1"), what="sentiment journal")\n            + read_jsonl_rows(path, what="sentiment journal"))', 'read_jsonl_rows(path, what="sentiment journal")')),
    ('OS9 record-without-the-counts', DY, _BUILD, '    pass'),
    ('OS10 unreadable-journal-raises', DY, '        logger.debug("day records: the messages\' tone not counted (%s)", type(e).__name__)\n        return {"said_read": 0, "said_upbeat": 0, "said_unhappy": 0, "said_version": SAID_COUNT_VERSION}', '        raise'),
    # ── days.py: the fill ──
    ('FL1 the-journals-first-day-filled', DY, _FIRST, _FIRST.replace('day <= first', 'day < first')),
    ('FL2 days-before-the-journal-filled', DY, _FIRST, _FIRST.replace('            if day <= first:\n                continue\n', '')),
    ('SR16 task-wording-held-by-the-live-path-read', DY, _DOUBT, _DOUBT.replace('if HELD_TASK in (held, doubt):', 'if HELD_TASK == doubt:')),
    ('SR16b task-wording-not-asked-here', DY, _DOUBT, _DOUBT.replace('if HELD_TASK in (held, doubt):', 'if HELD_TASK == held:')),
    ('SR16c sarcasm-not-asked-here', DY, _DOUBT, _DOUBT.replace('    if doubt == HELD_SARCASM:\n        held = HELD_SARCASM', '    pass')),
    ('SR16d text-that-is-no-text-raises', DY, _DOUBT, _DOUBT.replace('doubtful(label, text if isinstance(text, str) else "")', 'doubtful(label, text)')),
    ('OS8 count-version', DY, 'SAID_COUNT_VERSION = 2', 'SAID_COUNT_VERSION = 1'),
    ('FL3 counted-days-filled-again', DY, _WANT, _WANT.replace('                and not (_is_int(r.get("said_version")) and r.get("said_version") == SAID_COUNT_VERSION)]', '                ]')),
    ('FL3b older-version-not-counted-again', DY, _WANT, _WANT.replace('                and not (_is_int(r.get("said_version")) and r.get("said_version") == SAID_COUNT_VERSION)]', '                and "said_version" not in r]')),
    ('FL3c junk-version-kept', DY, _WANT, _WANT.replace('_is_int(r.get("said_version")) and r.get("said_version") == SAID_COUNT_VERSION', '"said_version" in r and r.get("said_version") != SAID_COUNT_VERSION - 1')),
    ('FL5 fill-not-written', DY, _FILLW, _FILLW.replace('if filled:', 'if False:')),
    ('FL6 file-rewritten-with-nothing-filled', DY, _FILLW, _FILLW.replace('if filled:', 'if True:')),
    ('FL10 no-copy-kept', DY, _KEEP, _KEEP.replace('            if not keep.exists():\n                _write_synced(keep, before)', '            pass')),
    ('FL11 copy-written-over', DY, _KEEP, _KEEP.replace('if not keep.exists():', 'if True:')),
    ('FL12 copy-of-the-filled-records', DY, _KEEP, _KEEP.replace('_write_synced(keep, before)', '_write_synced(keep, "".join(json.dumps(r, ensure_ascii=False) + "\\n" for r in recs))')),
    ('FL13 not-synced', DY, _SYNC, '        f.write(text)\n        f.flush()'),
    ('DS1 edge-stamp-raises-in-the-days', DY, _DMOMENT, _DMOMENT.replace('except OverflowError:', 'except ZeroDivisionError:')),
    ('DS2 year-one-is-a-moment', DY, _DMOMENT, _DMOMENT.replace('1971 <= at.year <= 9998', 'at.year <= 9998')),
    ('DS3 year-9999-is-a-moment', DY, _DMOMENT, _DMOMENT.replace('1971 <= at.year <= 9998', '1971 <= at.year')),
    ('DS4 1971-is-no-moment', DY, _DMOMENT, _DMOMENT.replace('1971 <= at.year', '1971 < at.year')),
    ('DS5 9998-is-no-moment', DY, _DMOMENT, _DMOMENT.replace('at.year <= 9998', 'at.year < 9998')),
    ('FL4 fill-not-stamped', DY, '            r["said_filled_at"] = stamp\n', ''),
    ('FL7 fill-never-run', DY, _FILLCALL, '            pass'),
    ('FL8 fill-from-the-day-only', DY, '            r.update(owner_said(home, day, tz=tz, rows=rows))', '            r.update(owner_said(home, day, tz=tz, rows=[]))'),
    ('FL9 no-journal-raises', DY, '        if first is None:\n            return []\n        stamp', '        stamp'),
]

PINS = ["tests/test_4xn_character.py", "tests/test_4vu_dial_signals.py", "tests/test_4ug_character.py",
        "tests/test_4vf_replay.py", "tests/test_4ve_intent_character.py", "tests/test_4uh_warmth.py",
        "tests/test_4us_mood_visible.py", "tests/test_4up_character_eval.py", "tests/test_4uh_personality.py",
        "tests/test_4uh_loop.py"]
#: the no-op control runs every pin file: it must pass all of them
CONTROL_PINS = list(PINS)
TIMEOUT = 900


def _load_4vu():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import mutate_4vu as old
    return [(f"4VU:{lab}", f, a, b) for lab, f, a, b in old.MUT if not lab.startswith("CONTROL")]


def _worker_tree(n):
    tree = os.path.join(WORK, f"w{n}")
    shutil.rmtree(tree, ignore_errors=True)
    shutil.copytree(os.path.join(ROOT, "src"), os.path.join(tree, "src"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return tree


def _run(tree, files):
    home = tempfile.mkdtemp(prefix="ghost4xn_")
    env = {k: v for k, v in os.environ.items() if k not in ("FORCE_COLOR", "GHOST_INTENT", "GHOST_CHARACTER")}
    env.update(PYTHONPATH=os.path.join(tree, "src"), PYTHONDONTWRITEBYTECODE="1", GHOST_API_KEY="x", GHOST_HOME=home)
    try:
        p = subprocess.run([PY, "-m", "pytest", *files, "-x", "-q", "-p", "no:cacheprovider", "-p", "no:randomly"],
                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=TIMEOUT)
        tail = [ln for ln in p.stdout.splitlines() if ln.startswith(("FAILED", "ERROR")) or " passed" in ln
                or " failed" in ln or " error" in ln]
        return p.returncode, (tail[0] if tail else p.stdout[-200:].replace("\n", " "))[:170]
    except subprocess.TimeoutExpired:
        return -1, "timeout"
    finally:
        shutil.rmtree(home, ignore_errors=True)


def main():
    args = sys.argv[1:] or ["all"]
    workers = 6
    if args[0].startswith("-j"):
        workers = int(args[0][2:])
        args = args[1:] or ["all"]
    mode = args[0]
    muts = list(MUT)
    if mode in ("all", "4vu", "check", "rerun"):
        muts += _load_4vu()
    originals = {f: open(os.path.join(ROOT, f), encoding="utf-8").read() for f in sorted({m[1] for m in muts})}
    bad = [lab for lab, f, old, new in muts if originals[f].count(old) != 1 or old == new]
    if bad:
        raise SystemExit(f"anchors not unique/absent (or a mutant that changes nothing): {bad}")
    if len({m[0] for m in muts}) != len(muts):
        raise SystemExit("duplicate mutant label")
    missing = [p for p in PINS if not os.path.exists(os.path.join(ROOT, p))]
    if missing:
        raise SystemExit(f"test files not found: {missing}")
    if mode == "check":
        print(f"anchors ok: {len(MUT)} new mutants + {len(muts) - len(MUT)} of mutate_4vu; {len(PINS)} test files")
        return
    controls = [m for m in MUT if m[0].startswith("CONTROL")]
    if mode == "new":
        batch = list(MUT)
    elif mode == "4vu":
        batch = controls + [m for m in muts if m[0].startswith("4VU:")]
    elif mode == "rerun":
        want = set(args[1:])
        batch = controls + [m for m in muts if not m[0].startswith("CONTROL")
                            and (m[0].split(" ")[0] in want or m[0].split(" ")[0].replace("4VU:", "") in want)]
    else:
        batch = muts
    os.makedirs(WORK, exist_ok=True)
    trees = [_worker_tree(i) for i in range(workers)]
    free = list(trees)
    print(f"{len(batch)} mutants; {len(PINS)} test files; {workers} private copies of src/ under {WORK}", flush=True)

    def one(m):
        lab, f, old, new = m
        tree = free.pop()
        path = os.path.join(tree, f)
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(originals[f].replace(old, new))
            rc, tail = _run(tree, CONTROL_PINS if lab.startswith("CONTROL") else PINS)
        finally:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(originals[f])
            free.append(tree)
        status = "KILLED" if rc == 1 else "SURVIVED" if rc == 0 else "TIMEOUT" if rc == -1 else f"BROKEN(rc={rc})"
        print(f"  {status:9} {lab} — {tail}", flush=True)
        return lab, status, tail
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(one, batch))
    # the real tree was never written to
    drift = [f for f, text in originals.items() if open(os.path.join(ROOT, f), encoding="utf-8").read() != text]
    by = {}
    for _lab, st, _t in res:
        by[st] = by.get(st, 0) + 1
    print("SUMMARY " + " ".join(f"{k.lower()}={v}" for k, v in sorted(by.items())), flush=True)
    ok = True
    for lab, st, tail in res:
        want = "SURVIVED" if lab.startswith("CONTROL no-op") else "KILLED"
        if st != want:
            ok = False
            print(f"  NOT {want}: {st} {lab} — {tail}", flush=True)
    if drift:
        raise SystemExit(f"the real tree changed during the run: {drift}")
    for t in trees:
        shutil.rmtree(t, ignore_errors=True)
    print("controls and every mutant as expected" if ok else "see the lines above", flush=True)


if __name__ == "__main__":
    main()
