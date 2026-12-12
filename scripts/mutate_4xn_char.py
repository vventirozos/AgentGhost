#!/usr/bin/env python3
r"""§4XN battery — the character's dials under rule 6 (warmth's level on its scale: `_warm_day`, `warm_pool`,
`warm_reading`, `_scale`, `_anchor`, `_set_scale`, `_veto_scale`, `_sound_scale`, `_warm_offset`, `_close_scale`,
`_propose_warmth`, the scale in `set_dial` / `veto` / `reset` / `replay_path` and its two walks, the owner's view; humour's standing rule: (`selfhood/character.py`: `_standing_of`, `_window_standings`,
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
_LAST = '            os.replace(tmp, log)\n            # … and the character LAST: its rule version is what says the replay is done (``needs_replay``)\n            state["dials"] = dict(end["dials"])\n            state["changed"] = dict(end["changed"])\n            state["warm_scale"] = end["warm_scale"]\n            state["rule"] = RULE_VERSION\n            _write(home, state)\n'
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
_PATH = '        new_rows, end = replay_path(rows, days, state["daily_through"],      # no lock held'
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

_WDAY = '    if not _sound(rec, WARM_COUNTS) or "said_upbeat" not in rec or not _has_said(rec):'
_WVER = '    if _count(rec, "said_version") != _D.SAID_COUNT_VERSION or upbeat > read:'
_WGOT = '    got = [(str(d.get("date") or ""), r) for d, r in ((d, _warm_day(d)) for d in ordered[-WARM_SPAN:])\n           if r is not None][-WARM_WINDOW_DAYS:]'
_WSHARE = '    return {**pool, "share": pool["warm"] / pool["msgs"]}'
_WMIN = '    if pool["days"] < WARM_WINDOW_DAYS or pool["msgs"] < WARM_MIN_MSGS:'
_WSC = '    if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0 <= c <= 1:'
_WSH = '    if isinstance(h, bool) or not isinstance(h, int) or not -LIMIT <= h <= LIMIT:'
_WSA = '    if not at or (today and at > today):'
_WSQ = '            **({"quiet": raw["quiet"]} if isinstance(raw.get("quiet"), int) and raw["quiet"] in (-1, 1)\n               and not isinstance(raw["quiet"], bool) else {})}'
_WANC = '    return {"centre": round(reading["share"], 4), "home": clamp(home), "at": day, "from": reading["from"],'
_WKEEP = '    out = {**{k: v for k, v in scale.items() if k != "quiet"}, "home": clamp(home), "at": day}\n'
_WSIDE = '    side = next((q for q in (-1, 1) if reading is not None\n                 and _warm_offset(reading["share"], scale["centre"], q) * q > 0), 0)\n    return {**out, "quiet": side} if side else out\n'
_WVETO = '    if abs(old - scale["home"]) < abs(back - scale["home"]):             # it was on its way home\n        return _set_scale(scale, reading, back, day)\n    return {**scale, "quiet": 1 if old > back else -1}\n'
_WLVETO = '            upto = _days_until(home, day)\n            state["warm_scale"] = _veto_scale(_sound_scale(state, log_rows(home), upto, day), old, back, day,\n                                              warm_reading(upto))'
_WOUP = '    while t < LIMIT and round(share - _warm_edge(centre, t), 9) >= WARM_MARGIN:'
_WODN = '    while t > -LIMIT and round(_warm_edge(centre, t - 1) - share, 9) >= WARM_MARGIN:'
_WQUIET = '        if quiet and reading is not None and _warm_offset(reading["share"], scale["centre"], quiet) * quiet <= 0:'
_WFULL = '    if reading is None:\n        return None\n    return _anchor('
_WHOME = '    return _anchor(reading, clamp((state.get("dials") or {}).get("warmth", 0)), day)'
_WSTEP = '    if target == old or (target - old) * scale.get("quiet", 0) > 0:      # there, or the way the owner said no to'
_WTARGET = '    off = _warm_offset(share, centre, old - home)\n    target = clamp(home + off)\n'
_WNONE = '    if scale is None or reading is None:\n        return None\n    old = clamp(state["dials"].get("warmth", 0))'
_WSET = '        state["changed"][d] = _mood_day(now)\n        if d in LEVEL:\n            _owner_put(home, state, now)\n        _write(home, state)\n        _log(home, {"at": _iso(now), "kind": KIND_OWNER,'
_WNOW = '    day = _mood_day(now)\n    days = _days_until(home, day)\n    state["warm_scale"] = _set_scale(_sound_scale(state, log_rows(home), days, day), warm_reading(days),\n'
_WKEPT = '    sound = _scale(kept)\n    got = end["warm_scale"]\n    if sound is not None and (got is None or (got["centre"], got["from"]) != (sound["centre"], sound["from"])):\n        out, end = _replay_walk(rows, days, through, lived=True)\n        end["warm_scale"] = sound\n'
_WYSTART = '            if is_reset_row(r):\n                scale = _set_scale(scale, reading_at(r), dials["warmth"], day)\n            elif not lived:\n                scale = None'
_WYSET = '            if d in LEVEL:\n                scale = (_veto_scale(scale, row["from"], to, day, reading_at(r)) if row["kind"] == KIND_VETO\n                         else _set_scale(scale, reading_at(r), to, day))'
_WYSAME = '            if to == dials[d]:\n                if d in LEVEL and kind == KIND_OWNER:\n'
_WSOUND = '    sound = _scale(state.get("warm_scale"), today)\n    if sound is not None or warm_reading(days) is None:\n        return sound\n    try:\n        end = replay_path(rows, days, _real_date(state.get("daily_through")))[1]\n'
_WDSOUND = '            state["warm_scale"] = _sound_scale(state, log_rows(home), usable, today)\n'
_WSAME = '            scale = _sound_scale(state, log_rows(home), _days_until(home, day), day) if d in LEVEL else None\n            if scale is None or scale["home"] == new:\n                if scale is not None and _scale(state.get("warm_scale"), day) is None:\n                    state["warm_scale"] = scale          # worked out again (seconds on a long history): kept,\n                    _write(home, state)                  # so the next answer does not pay for it again\n                return state, f"{d} is already at {old:+d}"\n            state["changed"][d] = day\n            _owner_put(home, state, now)\n            _write(home, state)\n            _log(home, {"at": _iso(now), "kind": KIND_OWNER, "dial": d, "from": old, "to": new,\n'
_WLIVED = '        if lived and d in LEVEL and kind in (KIND_OWNER, KIND_VETO, KIND_MOVE):\n'
_WLROW = '                out.append({**r, "rule": RULE_VERSION, "kept": _rule_of({"rule": r.get("kept")}, absent=_rule_of(r)),\n                            **({"through": read} if read else {})})\n'
_WLCLOSE = '        if not lived:\n            scale = _close_scale(seen, {"dials": dials, "warm_scale": scale}, done)\n'
_WLSTANDS = '                or (lived and r.get("kind") == KIND_MOVE and resolve_dial(r.get("dial")) in LEVEL))\n'
_WMATCH = '                    scale = _set_scale(scale, reading_at(r), to, day)\n                    if day:\n                        changed[d] = day\n                    out.append({**{k: v for k, v in r.items() if k not in ("of", "of_to")}, "dial": d, "to": to,\n                                "from": to})\n'
_WSIDEW = '    side = ("about where my scale is centred" if off == 0 else\n            f"clearly {\'more\' if off > 0 else \'less\'} than where my scale is centred")\n'
_WEND = "{'' if target == home + off else ', the end of the dial'}"
_WVIEW = '            f"a day, when the share of warm messages is {pts(u1 + m)} points above the scale\'s centre or "\n            f"{pts(d1 + m)} below it (a second step at {pts(u2 + m)} above, or {pts(d2 + m)} below), and comes "\n            f"back when the share is within {pts(u1 - m)} points again (within {pts(u2 - m)} above or "\n            f"{pts(d2 - m)} below for the second step).")\n'
_WVQ = '        if scale.get("quiet"):\n            c = scale["centre"]\n            said += (f" For now warmth makes no step {\'warmer\' if scale[\'quiet\'] > 0 else \'drier\'}: you set it, "\n'
_WVQB = 'f"share is back between {max(0.0, c - d1 + m):.0%} and {min(1.0, c + u1 - m):.0%}.")'
_WCMD = '    if "→" in said or HOME_NOW in said:\n'
_WRESETW = '        said += ("; for humour and directness the days before today no longer count toward a move (warmth goes "\n                 "on reading its last month of messages, from its starting position)")\n'
LP = "src/ghost_agent/selfhood/loop.py"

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
    ('RO1 character-written-first', CH, _ARCH, '            state["dials"] = dict(end["dials"])\n            state["changed"] = dict(end["changed"])\n            state["warm_scale"] = end["warm_scale"]\n            state["rule"] = RULE_VERSION\n            _write(home, state)\n' + _ARCH),
    ('RO2 character-written-before-the-rename', CH, _LAST, '            state["dials"] = dict(end["dials"])\n            state["changed"] = dict(end["changed"])\n            state["warm_scale"] = end["warm_scale"]\n            state["rule"] = RULE_VERSION\n            _write(home, state)\n            os.replace(tmp, log)\n'),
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
    ('RP1 path-worked-out-under-the-lock', CH, _PATH, '        with _LOCK:\n          new_rows, end = replay_path(rows, days, state["daily_through"],'),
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
    # ══ rule 6: warmth's level ══
    ('WL1 window-29', CH, 'WARM_WINDOW_DAYS = 30', 'WARM_WINDOW_DAYS = 29'),
    ('WL2 window-31', CH, 'WARM_WINDOW_DAYS = 30', 'WARM_WINDOW_DAYS = 31'),
    ('WL3 span-209', CH, 'WARM_SPAN = 210', 'WARM_SPAN = 209'),
    ('WL4 span-211', CH, 'WARM_SPAN = 210', 'WARM_SPAN = 211'),
    ('WL7 min-msgs-249', CH, 'WARM_MIN_MSGS = 250', 'WARM_MIN_MSGS = 249'),
    ('WL8 min-msgs-251', CH, 'WARM_MIN_MSGS = 250', 'WARM_MIN_MSGS = 251'),
    ('WL9 up-one-at-9', CH, 'WARM_UP = (0.10, 0.25)', 'WARM_UP = (0.09, 0.25)'),
    ('WL10 up-one-at-11', CH, 'WARM_UP = (0.10, 0.25)', 'WARM_UP = (0.11, 0.25)'),
    ('WL11 up-two-at-24', CH, 'WARM_UP = (0.10, 0.25)', 'WARM_UP = (0.10, 0.24)'),
    ('WL12 up-two-at-26', CH, 'WARM_UP = (0.10, 0.25)', 'WARM_UP = (0.10, 0.26)'),
    ('WL13 down-one-at-9', CH, 'WARM_DOWN = (0.10, 0.20)', 'WARM_DOWN = (0.09, 0.20)'),
    ('WL14 down-one-at-11', CH, 'WARM_DOWN = (0.10, 0.20)', 'WARM_DOWN = (0.11, 0.20)'),
    ('WL15 down-two-at-19', CH, 'WARM_DOWN = (0.10, 0.20)', 'WARM_DOWN = (0.10, 0.19)'),
    ('WL16 down-two-at-21', CH, 'WARM_DOWN = (0.10, 0.20)', 'WARM_DOWN = (0.10, 0.21)'),
    ('WL17 margin-2', CH, 'WARM_MARGIN = 0.03', 'WARM_MARGIN = 0.02'),
    ('WL18 margin-4', CH, 'WARM_MARGIN = 0.03', 'WARM_MARGIN = 0.04'),
    ('WL19 no-margin', CH, 'WARM_MARGIN = 0.03', 'WARM_MARGIN = 0.0'),
    ('WL20 warmth-by-its-days-standing', CH, 'LEVEL = ("warmth",)', 'LEVEL = ()'),
    ('WL21 humour-a-level-too', CH, 'LEVEL = ("warmth",)', 'LEVEL = ("warmth", "humour")'),
    ('WL22 unhappy-read-again', CH, 'WARM_COUNTS = ("said_version", "said_read", "said_upbeat")', 'WARM_COUNTS = ("said_version", "said_read", "said_upbeat", "said_unhappy")'),
    ('WL23 damaged-warm-count-believed', CH, 'WARM_COUNTS = ("said_version", "said_read", "said_upbeat")', 'WARM_COUNTS = ("said_version", "said_read")'),
    ('WL24 damaged-read-count-believed', CH, 'WARM_COUNTS = ("said_version", "said_read", "said_upbeat")', 'WARM_COUNTS = ("said_version", "said_upbeat")'),
    ('WL25 damaged-version-believed', CH, 'WARM_COUNTS = ("said_version", "said_read", "said_upbeat")', 'WARM_COUNTS = ("said_read", "said_upbeat")'),
    # a day that carries the counts
    ('WD1 damaged-counts-carried', CH, _WDAY, _WDAY.replace('not _sound(rec, WARM_COUNTS) or ', '')),
    ('WD2 no-warm-count-is-none-warm', CH, _WDAY, _WDAY.replace('or "said_upbeat" not in rec ', '')),
    ('WD3 nothing-read-is-a-day', CH, _WDAY, _WDAY.replace(' or not _has_said(rec)', '')),
    ('WD4 any-version-carried', CH, _WVER, _WVER.replace('_count(rec, "said_version") != _D.SAID_COUNT_VERSION or ', '')),
    ('WD5 older-versions-carried', CH, _WVER, _WVER.replace('!= _D.SAID_COUNT_VERSION', '> _D.SAID_COUNT_VERSION')),
    ('WD6 more-warm-than-read-carried', CH, _WVER, _WVER.replace(' or upbeat > read', '')),
    ('WD7 all-warm-not-carried', CH, _WVER, _WVER.replace('upbeat > read', 'upbeat >= read')),
    ('WD8 warm-and-read-swapped', CH, '    return read, upbeat\n\n\ndef warm_pool', '    return upbeat, read\n\n\ndef warm_pool'),
    # the pool and the reading
    ('WP1 every-record-looked-at', CH, _WGOT, _WGOT.replace('ordered[-WARM_SPAN:]', 'ordered')),
    ('WP2 every-day-pooled', CH, _WGOT, _WGOT.replace('[-WARM_WINDOW_DAYS:]', '')),
    ('WP3 first-days-pooled', CH, _WGOT, _WGOT.replace('[-WARM_WINDOW_DAYS:]', '[:WARM_WINDOW_DAYS]')),
    ('WP4 from-is-the-last-day', CH, '"from": got[0][0] if got else "", "to": got[-1][0] if got else ""}', '"from": got[-1][0] if got else "", "to": got[-1][0] if got else ""}'),
    ('WP5 to-is-the-first-day', CH, '"from": got[0][0] if got else "", "to": got[-1][0] if got else ""}', '"from": got[0][0] if got else "", "to": got[0][0] if got else ""}'),
    ('WP6 msgs-are-the-warm-ones', CH, '"msgs": sum(r[0] for _d, r in got), "warm": sum(r[1] for _d, r in got)', '"msgs": sum(r[1] for _d, r in got), "warm": sum(r[1] for _d, r in got)'),
    ('WP7 a-mean-of-the-days-shares', CH, _WSHARE, '    return {**pool, "share": sum(r[1] / r[0] for r in (_warm_day(d) for d in ordered[-WARM_SPAN:]) if r) / pool["days"]}'),
    ('WP8 reading-from-days-alone', CH, _WMIN, _WMIN.replace(' or pool["msgs"] < WARM_MIN_MSGS', '')),
    ('WP9 reading-from-messages-alone', CH, _WMIN, _WMIN.replace('pool["days"] < WARM_WINDOW_DAYS or ', '')),
    ('WP10 reading-from-29-days', CH, _WMIN, _WMIN.replace('pool["days"] < WARM_WINDOW_DAYS', 'pool["days"] < WARM_WINDOW_DAYS - 1')),
    ('WP31 reading-from-a-fortnight', CH, _WMIN, _WMIN.replace('pool["days"] < WARM_WINDOW_DAYS', 'pool["days"] < 14')),
    ('WP11 reading-needs-one-message-more', CH, _WMIN, _WMIN.replace('pool["msgs"] < WARM_MIN_MSGS', 'pool["msgs"] <= WARM_MIN_MSGS')),
    ('WP12 share-of-the-days', CH, _WSHARE, _WSHARE.replace('pool["warm"] / pool["msgs"]', 'pool["warm"] / pool["days"]')),
    # the stored scale
    ('WS1 anything-is-a-scale', CH, '    if not isinstance(raw, dict):\n        return None\n    c, h, at', '    c, h, at'),
    ('WS2 a-truth-value-is-a-centre', CH, _WSC, _WSC.replace('isinstance(c, bool) or ', '')),
    ('WS3 a-text-is-a-centre', CH, _WSC, _WSC.replace('not isinstance(c, (int, float)) or ', '')),
    ('WS4 any-number-is-a-centre', CH, _WSC, _WSC.replace(' or not 0 <= c <= 1', '')),
    ('WS5 centre-above-one', CH, _WSC, _WSC.replace('not 0 <= c <= 1', 'not 0 <= c')),
    ('WS6 centre-below-zero', CH, _WSC, _WSC.replace('not 0 <= c <= 1', 'not c <= 1')),
    ('WS7 centre-one-is-none', CH, _WSC, _WSC.replace('not 0 <= c <= 1', 'not 0 <= c < 1')),
    ('WS8 centre-zero-is-none', CH, _WSC, _WSC.replace('not 0 <= c <= 1', 'not 0 < c <= 1')),
    ('WS9 a-truth-value-is-a-home', CH, _WSH, _WSH.replace('isinstance(h, bool) or ', '')),
    ('WS10 a-fraction-is-a-home', CH, _WSH, _WSH.replace('not isinstance(h, int) or ', '')),
    ('WS11 any-number-is-a-home', CH, _WSH, _WSH.replace(' or not -LIMIT <= h <= LIMIT', '')),
    ('WS12 home-at-the-end-is-none', CH, _WSH, _WSH.replace('not -LIMIT <= h <= LIMIT', 'not -LIMIT < h < LIMIT')),
    ('WS13 a-scale-without-its-day', CH, _WSA, _WSA.replace('not at or ', '')),
    ('WS14 a-scale-from-the-future', CH, _WSA, _WSA.replace(' or (today and at > today)', '')),
    ('WS15 a-scale-of-today-is-none', CH, _WSA, _WSA.replace('at > today', 'at >= today')),
    ('WS16 quiet-never-read', CH, _WSQ, _WSQ.replace('isinstance(raw.get("quiet"), int)', 'False')),
    ('WS17 quiet-any-number', CH, _WSQ, _WSQ.replace(' and raw["quiet"] in (-1, 1)', '')),
    ('WS18 quiet-a-truth-value', CH, _WSQ, _WSQ.replace('\n               and not isinstance(raw["quiet"], bool)', '')),
    ('WS19 quiet-a-fraction', CH, _WSQ, _WSQ.replace('isinstance(raw.get("quiet"), int) and ', '')),
    ('WS20 from-not-checked', CH, '"at": at, "from": _real_date(raw.get("from")),', '"at": at, "from": raw.get("from"),'),
    ('WS21 days-not-read', CH, '"days": _count(raw, "days"), "msgs": _count(raw, "msgs"),', '"days": 0, "msgs": _count(raw, "msgs"),'),
    ('WS22 msgs-not-read', CH, '"days": _count(raw, "days"), "msgs": _count(raw, "msgs"),', '"days": _count(raw, "days"), "msgs": 0,'),
    # anchoring
    ('WA1 centre-not-rounded', CH, _WANC, _WANC.replace('round(reading["share"], 4)', 'reading["share"]')),
    ('WA2 centre-to-two-places', CH, _WANC, _WANC.replace('round(reading["share"], 4)', 'round(reading["share"], 2)')),
    ('WA3 home-not-clamped', CH, _WANC, _WANC.replace('"home": clamp(home), "at": day, "from"', '"home": home, "at": day, "from"')),
    ('WA4 anchored-on-its-windows-last-day', CH, _WANC, _WANC.replace('"at": day, "from": reading["from"]', '"at": reading["to"], "from": reading["from"]')),
    ('WA5 from-is-the-day', CH, _WANC, _WANC.replace('"from": reading["from"]', '"from": day')),
    ('WA6 a-setting-centres-on-the-reading', CH, _WKEEP, _WKEEP.replace('"at": day}', '"at": day, **({"centre": round(reading["share"], 4)} if reading is not None else {})}')),
    ('WA7 a-setting-leaves-home', CH, _WKEEP, _WKEEP.replace('"home": clamp(home), "at": day}', '"at": day}')),
    ('WA8 a-setting-leaves-the-day', CH, _WKEEP, _WKEEP.replace('"home": clamp(home), "at": day}', '"home": clamp(home)}')),
    ('WA9 quiet-outlives-a-setting', CH, _WKEEP, _WKEEP.replace('{k: v for k, v in scale.items() if k != "quiet"}', 'scale')),
    ('WA10 a-setting-home-not-clamped', CH, _WKEEP, _WKEEP.replace('"home": clamp(home), "at": day}', '"home": home, "at": day}')),
    ('WA11 a-setting-with-no-scale-raises', CH, '    if scale is None:\n        return None\n    out = {**{k: v for k, v in scale.items() if k != "quiet"}', '    out = {**{k: v for k, v in (scale or {}).items() if k != "quiet"}'),
    ('WA12 a-setting-with-no-scale-makes-one', CH, '    if scale is None:\n        return None\n    out = {**{k: v for k, v in scale.items() if k != "quiet"}', '    if scale is None:\n        return _anchor(reading, home, day) if reading is not None else None\n    out = {**{k: v for k, v in scale.items() if k != "quiet"}'),
    ('WA13 a-setting-never-quiet', CH, _WSIDE, _WSIDE.replace('    return {**out, "quiet": side} if side else out\n', '    return out\n')),
    ('WA14 a-setting-quiets-the-other-side', CH, _WSIDE, _WSIDE.replace('"quiet": side}', '"quiet": -side}')),
    ('WA15 outside-read-from-home', CH, _WSIDE, _WSIDE.replace('scale["centre"], q) * q > 0', 'scale["centre"], 0) * q > 0')),
    ('WA16 only-the-cold-side-quiets', CH, _WSIDE, _WSIDE.replace('for q in (-1, 1)', 'for q in (-1,)')),
    ('WA17 only-the-warm-side-quiets', CH, _WSIDE, _WSIDE.replace('for q in (-1, 1)', 'for q in (1,)')),
    ('WA18 a-reading-at-home-quiets', CH, _WSIDE, _WSIDE.replace('q) * q > 0', 'q) * q >= 0')),
    ('WA19 a-setting-with-no-reading-raises', CH, _WSIDE, _WSIDE.replace('if reading is not None\n                 and _warm_offset', 'if _warm_offset')),
    # a move taken back
    ('WV1 quiet-the-other-way', CH, _WVETO, _WVETO.replace('"quiet": 1 if old > back else -1}', '"quiet": -1 if old > back else 1}')),
    ('WV2 no-quiet', CH, _WVETO, _WVETO.replace('    return {**scale, "quiet": 1 if old > back else -1}\n', '    return dict(scale)\n')),
    ('WV3 every-veto-makes-home', CH, _WVETO, _WVETO.replace('if abs(old - scale["home"]) < abs(back - scale["home"]):', 'if True:                                                 ')),
    ('WV3b the-way-home-taken-back-is-not-home', CH, _WVETO, _WVETO.replace('if abs(old - scale["home"]) < abs(back - scale["home"]):', 'if False:                                                ')),
    ('WV3c home-when-the-step-went-away', CH, _WVETO, _WVETO.replace('abs(old - scale["home"]) < abs(back - scale["home"])', 'abs(old - scale["home"]) > abs(back - scale["home"])')),
    ('WV3d the-way-home-with-a-rule-of-its-own', CH, _WVETO, _WVETO.replace('return _set_scale(scale, reading, back, day)', 'return {**scale, "home": clamp(back), "at": day, "quiet": 1 if old > back else -1}')),
    ('WV3e the-way-home-read-with-no-reading', CH, _WVETO, _WVETO.replace('_set_scale(scale, reading, back, day)', '_set_scale(scale, None, back, day)')),
    ('WV3f the-way-home-makes-the-old-value-home', CH, _WVETO, _WVETO.replace('_set_scale(scale, reading, back, day)', '_set_scale(scale, reading, old, day)')),
    ('WV4 an-away-veto-is-a-setting-too', CH, _WVETO, _WVETO.replace('    return {**scale, "quiet": 1 if old > back else -1}\n', '    return _set_scale(scale, reading, back, day)\n')),
    ('WV6 veto-with-no-scale-raises', CH, '    if scale is None:\n        return None\n    if abs(old - scale["home"]) < abs(back - scale["home"]):', '    if abs(old - scale["home"]) < abs(back - scale["home"]):'),
    ('WV7 live-veto-is-a-setting', CH, _WLVETO, '            _owner_put(home, state, now)'),
    ('WV8 live-veto-leaves-the-scale', CH, _WLVETO, '            upto = None'),
    ('WV9 live-veto-way-turned', CH, _WLVETO, _WLVETO.replace('old, back, day,', 'back, old, day,')),
    ('WV9b live-veto-reads-no-reading', CH, _WLVETO, _WLVETO.replace('warm_reading(upto))', 'None)')),
    ('WV9c live-veto-reads-every-record', CH, _WLVETO, _WLVETO.replace('upto = _days_until(home, day)', 'upto = _days_until(home)')),
    ('WV31 live-veto-trusts-the-stored-scale', CH, _WLVETO, _WLVETO.replace('_sound_scale(state, log_rows(home), upto, day)', '_scale(state.get("warm_scale"))')),
    ('WV10 any-dials-veto-touches-the-scale', CH, '        if d in LEVEL:                                       # … and the same move', '        if True:                                             # … and the same move'),
    # the edges
    ('WE1 second-step-down-at-the-first-edge', CH, '{-2: centre - WARM_DOWN[1], -1: centre - WARM_DOWN[0]', '{-2: centre - WARM_DOWN[0], -1: centre - WARM_DOWN[0]'),
    ('WE2 first-step-down-at-the-second-edge', CH, '{-2: centre - WARM_DOWN[1], -1: centre - WARM_DOWN[0]', '{-2: centre - WARM_DOWN[1], -1: centre - WARM_DOWN[1]'),
    ('WE3 second-step-up-at-the-first-edge', CH, '0: centre + WARM_UP[0], 1: centre + WARM_UP[1]}', '0: centre + WARM_UP[0], 1: centre + WARM_UP[0]}'),
    ('WE4 first-step-up-at-the-second-edge', CH, '0: centre + WARM_UP[0], 1: centre + WARM_UP[1]}', '0: centre + WARM_UP[1], 1: centre + WARM_UP[1]}'),
    ('WE5 up-edges-are-the-down-widths', CH, '0: centre + WARM_UP[0], 1: centre + WARM_UP[1]}', '0: centre + WARM_DOWN[0], 1: centre + WARM_DOWN[1]}'),
    ('WE6 down-edges-are-the-up-widths', CH, '{-2: centre - WARM_DOWN[1], -1: centre - WARM_DOWN[0]', '{-2: centre - WARM_UP[1], -1: centre - WARM_UP[0]'),
    ('WO1 up-only-past-the-margin', CH, _WOUP, _WOUP.replace('>= WARM_MARGIN', '> WARM_MARGIN')),
    ('WO2 down-only-past-the-margin', CH, _WODN, _WODN.replace('>= WARM_MARGIN', '> WARM_MARGIN')),
    ('WO3 float-noise-up', CH, _WOUP, _WOUP.replace('round(share - _warm_edge(centre, t), 9)', 'share - _warm_edge(centre, t)')),
    ('WO4 float-noise-down', CH, _WODN, _WODN.replace('round(_warm_edge(centre, t - 1) - share, 9)', '_warm_edge(centre, t - 1) - share')),
    ('WO5 one-edge-up-at-most', CH, _WOUP, _WOUP.replace('while t < LIMIT and', 'if t < LIMIT and')),
    ('WO6 one-edge-down-at-most', CH, _WODN, _WODN.replace('while t > -LIMIT and', 'if t > -LIMIT and')),
    ('WO7 no-margin-up', CH, _WOUP, _WOUP.replace('>= WARM_MARGIN', '>= 0')),
    ('WO8 no-margin-down', CH, _WODN, _WODN.replace('>= WARM_MARGIN', '>= 0')),
    ('WO9 offset-not-held-within-the-dial', CH, '    t = max(-LIMIT, min(LIMIT, offset))\n    while t < LIMIT and round(share', '    t = offset\n    while t < LIMIT and round(share'),
    ('WO10 never-up', CH, _WOUP, _WOUP.replace('while t < LIMIT and', 'while False and')),
    ('WO11 never-down', CH, _WODN, _WODN.replace('while t > -LIMIT and', 'while False and')),
    ('WO12 the-edge-below-read-as-the-edge-above', CH, _WODN, _WODN.replace('_warm_edge(centre, t - 1)', '_warm_edge(centre, t)')),
    # the scale at a close
    ('WC1 quiet-never-let-go', CH, _WQUIET, _WQUIET.replace('if quiet and reading is not None and', 'if False and reading is not None and')),
    ('WC2 quiet-let-go-at-once', CH, _WQUIET, _WQUIET.replace(' and _warm_offset(reading["share"], scale["centre"], quiet) * quiet <= 0', '')),
    ('WC3 quiet-let-go-only-past-home', CH, _WQUIET, _WQUIET.replace('* quiet <= 0', '* quiet < 0')),
    ('WC4 quiet-read-from-home', CH, _WQUIET, _WQUIET.replace('_warm_offset(reading["share"], scale["centre"], quiet)', '_warm_offset(reading["share"], scale["centre"], 0)')),
    ('WC5 quiet-let-go-with-no-reading', CH, _WQUIET, _WQUIET.replace('if quiet and reading is not None and _warm_offset(reading["share"], scale["centre"], quiet) * quiet <= 0', 'if quiet and (reading is None or _warm_offset(reading["share"], scale["centre"], quiet) * quiet <= 0)')),
    ('WC7 anchoring-without-a-reading-raises', CH, _WFULL, '    return _anchor('),
    ('WC8 first-home-is-the-start', CH, _WHOME, _WHOME.replace('clamp((state.get("dials") or {}).get("warmth", 0))', 'START["warmth"]')),
    ('WC9 the-scale-follows-the-reading', CH, '            scale = {k: v for k, v in scale.items() if k != "quiet"}\n        return scale\n', '            scale = {k: v for k, v in scale.items() if k != "quiet"}\n        scale = None\n'),
    # the step
    ('WM1 the-owners-no-ignored', CH, _WSTEP, _WSTEP.replace(' or (target - old) * scale.get("quiet", 0) > 0', '')),
    ('WM2 quiet-stops-both-ways', CH, _WSTEP, _WSTEP.replace('(target - old) * scale.get("quiet", 0) > 0', 'scale.get("quiet", 0)')),
    ('WM3 quiet-stops-the-other-way', CH, _WSTEP, _WSTEP.replace('(target - old) * scale.get("quiet", 0) > 0', '(target - old) * scale.get("quiet", 0) < 0')),
    ('WM4 all-the-way-at-once', CH, '    new = old + (1 if target > old else -1)\n    # (said by', '    new = target\n    # (said by'),
    ('WM5 step-the-wrong-way', CH, '    new = old + (1 if target > old else -1)\n    # (said by', '    new = old + (-1 if target > old else 1)\n    # (said by'),
    ('WM6 target-not-clamped', CH, _WTARGET, _WTARGET.replace('clamp(home + off)', 'home + off')),
    ('WM7 read-as-from-home', CH, _WTARGET, _WTARGET.replace('_warm_offset(share, centre, old - home)', '_warm_offset(share, centre, 0)')),
    ('WM8 home-forgotten', CH, _WTARGET, _WTARGET.replace('clamp(home + off)', 'clamp(off)')),
    ('WM9 moves-without-a-scale', CH, _WNONE, _WNONE.replace('scale is None or ', '')),
    ('WM10 moves-without-a-reading', CH, _WNONE, _WNONE.replace(' or reading is None', '')),
    ('WM11 words-say-more-for-less', CH, _WSIDEW, _WSIDEW.replace("'more' if off > 0 else 'less'", "'less' if off > 0 else 'more'")),
    ('WM12 words-never-say-about-the-centre', CH, _WSIDEW, _WSIDEW.replace('if off == 0 else', 'if False else')),
    ('WM31 about-the-centre-said-by-where-the-dial-can-go', CH, _WSIDEW, _WSIDEW.replace('if off == 0 else', 'if target == home else')),
    ('WM32 more-or-less-said-by-where-the-dial-can-go', CH, _WSIDEW, _WSIDEW.replace("'more' if off > 0 else 'less'", "'more' if target > home else 'less'")),
    ('WM33 the-end-of-the-dial-never-said', CH, _WEND, "{''}"),
    ('WM34 the-end-of-the-dial-always-said', CH, _WEND, "{', the end of the dial'}"),
    ('WM35 a-position-called-plus-zero', CH, '    return f"{n:+d}" if n else "0"\n', '    return f"{n:+d}"\n'),
    ('WM13 words-up-for-down', CH, "one step {'up' if new > old else 'down'}\"),", "one step {'down' if new > old else 'up'}\"),"),
    ('WM14 row-without-its-reading', CH, '            "reading": round(share, 4), "centre": centre, "home": home, "target": target,', '            "centre": centre, "home": home, "target": target,'),
    ('WM15 row-without-its-target', CH, '"home": home, "target": target,\n', '"home": home,\n'),
    ('WM16 warmth-not-proposed', CH, '        if dial in LEVEL:\n            mv = _propose_warmth(ordered, state)\n            if mv:', '        if dial in LEVEL:\n            mv = None\n            if mv:'),
    # the file
    ('WF1 scale-not-loaded', CH, '    state["warm_scale"] = _scale(raw.get("warm_scale"))\n', '    state["warm_scale"] = None\n'),
    ('WF2 scale-loaded-raw', CH, '    state["warm_scale"] = _scale(raw.get("warm_scale"))\n', '    state["warm_scale"] = raw.get("warm_scale")\n'),
    ('WF3 scale-not-written', CH, '        **({"warm_scale": _scale(state.get("warm_scale"))} if _scale(state.get("warm_scale")) else {}),\n', ''),
    # the daily rule and the owner's words
    ('WR1 a-scale-from-the-future-kept', CH, _WDSOUND, _WDSOUND.replace('_sound_scale(state, log_rows(home), usable, today)', '_scale(state.get("warm_scale"))')),
    ('WR1b a-damaged-scale-is-anchored-anew', CH, _WDSOUND, _WDSOUND.replace('_sound_scale(state, log_rows(home), usable, today)', '_scale(state.get("warm_scale"), today)')),
    ('WR1c worked-out-with-no-log', CH, _WDSOUND, _WDSOUND.replace('log_rows(home)', '[]')),
    ('WX1 sound-scale-trusts-the-future', CH, _WSOUND, _WSOUND.replace('_scale(state.get("warm_scale"), today)', '_scale(state.get("warm_scale"))')),
    ('WX2 never-worked-out-again', CH, _WSOUND, _WSOUND.replace('if sound is not None or warm_reading(days) is None:', 'if True:')),
    ('WX3 worked-out-through-no-day', CH, _WSOUND, _WSOUND.replace('_real_date(state.get("daily_through"))', '""')),
    ('WR2 no-scale-made-at-a-close', CH, '            state["warm_scale"] = _close_scale(usable, state, through)\n', ''),
    ('WR3 scale-anchored-on-the-day-before', CH, '            state["warm_scale"] = _close_scale(usable, state, through)\n', '            state["warm_scale"] = _close_scale(usable[:-1], state, through)\n'),
    ('WR4 setting-leaves-the-scale', CH, _WSET, _WSET.replace('        if d in LEVEL:\n            _owner_put(home, state, now)\n', '')),
    ('WR5 any-dials-setting-anchors', CH, _WSET, _WSET.replace('        if d in LEVEL:\n', '        if True:\n')),
    ('WR6 reset-leaves-the-scale', CH, '        _owner_put(home, state, now)              # rule 6: the starting warmth is home on its scale\n', ''),
    ('WR7 anchored-on-every-record', CH, _WNOW, _WNOW.replace('days = _days_until(home, day)', 'days = _days_until(home)')),
    ('WR8 anchored-with-no-reading', CH, _WNOW, _WNOW.replace('warm_reading(days),', 'None,')),
    ('WR9 a-setting-forgets-the-scale', CH, _WNOW, _WNOW.replace('_set_scale(_sound_scale(state, log_rows(home), days, day), ', '_set_scale(None, ')),
    ('WR31 a-setting-trusts-the-stored-scale', CH, _WNOW, _WNOW.replace('_sound_scale(state, log_rows(home), days, day)', '_scale(state.get("warm_scale"))')),
    ('WH1 the-same-value-is-never-home', CH, _WSAME, _WSAME.replace('_sound_scale(state, log_rows(home), _days_until(home, day), day) if d in LEVEL else None', 'None')),
    ('WH2 any-dials-same-value-is-home', CH, _WSAME, _WSAME.replace(' if d in LEVEL else None', ' if True else None')),
    ('WH3 the-same-value-at-home-writes-a-row', CH, _WSAME, _WSAME.replace('if scale is None or scale["home"] == new:', 'if scale is None:')),
    ('WH4 the-same-value-not-dated', CH, _WSAME, _WSAME.replace('            state["changed"][d] = day\n', '')),
    ('WH5 the-same-value-leaves-the-scale', CH, _WSAME, _WSAME.replace('            _owner_put(home, state, now)\n', '')),
    ('WH6 the-same-value-not-written', CH, _WSAME, _WSAME.replace('            _owner_put(home, state, now)\n            _write(home, state)\n', '            _owner_put(home, state, now)\n')),
    ('WH7 the-same-value-trusts-the-stored-scale', CH, _WSAME, _WSAME.replace('_sound_scale(state, log_rows(home), _days_until(home, day), day)', '_scale(state.get("warm_scale"))')),
    ('WH8 the-same-values-row-says-another-from', CH, _WSAME, _WSAME.replace('"from": old, "to": new,', '"from": scale["home"], "to": new,')),
    ('WH9 command-says-nothing-changed', CH, _WCMD, '    if "→" in said:\n'),
    ('WH10 a-scale-worked-out-for-an-answer-is-not-kept', CH, _WSAME, _WSAME.replace('                if scale is not None and _scale(state.get("warm_scale"), day) is None:', '                if False:')),
    ('WH11 the-answer-rewrites-a-sound-scale-file', CH, _WSAME, _WSAME.replace(' and _scale(state.get("warm_scale"), day) is None:', ':')),
    ('WH12 the-worked-out-scale-set-but-not-written', CH, _WSAME, _WSAME.replace('                    _write(home, state)                  # so the next answer does not pay for it again\n', '')),
    ('WW17 the-same-value-row-reads-as-a-move-in-the-story', CH, '        if kind == KIND_OWNER and r.get("from") == r.get("to") and span != "?":', '        if False:'),
    ('WW19 every-setting-reads-as-home-in-the-story', CH, 'if kind == KIND_OWNER and r.get("from") == r.get("to") and span != "?":', 'if kind == KIND_OWNER and span != "?":'),
    ('WR10 unreadable-days-stop-a-setting', CH, '    except Exception as e:  # noqa: BLE001 — the owner\'s command never fails on the day records\n        logger.warning("character: the day records could not be read (%s)", type(e).__name__)\n        return []', '    except ZeroDivisionError:\n        return []'),
    ('WR11 unreadable-days-not-said', CH, '        logger.warning("character: the day records could not be read (%s)", type(e).__name__)\n', ''),
    ('WR12 days-after-the-day-read', CH, 'if not day or str(d.get("date")) <= day]', 'if True]'),
    ('WR13 no-day-reads-nothing', CH, 'if not day or str(d.get("date")) <= day]', 'if str(d.get("date")) <= day]'),
    ('WR14 unpin-words-for-warmth', CH, 'f"{d} is free to move again" + ("" if d in LEVEL else', 'f"{d} is free to move again" + ("" if False else'),
    ('WR15 unpin-words-for-humour', CH, 'f"{d} is free to move again" + ("" if d in LEVEL else', 'f"{d} is free to move again" + ("" if True else'),
    # the replay
    ('WY1 kept-scale-never-used', CH, _WKEPT, _WKEPT.replace('    sound = _scale(kept)\n', '    sound = None\n')),
    ('WY2 warmth-always-as-lived', CH, _WKEPT, _WKEPT.replace('if sound is not None and (got is None or (got["centre"], got["from"]) != (sound["centre"], sound["from"])):', 'if sound is not None:')),
    ('WY3 only-the-centre-compared', CH, _WKEPT, _WKEPT.replace('(got["centre"], got["from"]) != (sound["centre"], sound["from"])', 'got["centre"] != sound["centre"]')),
    ('WY4 only-the-first-day-compared', CH, _WKEPT, _WKEPT.replace('(got["centre"], got["from"]) != (sound["centre"], sound["from"])', 'got["from"] != sound["from"]')),
    ('WY5 no-scale-from-the-records-raises', CH, _WKEPT, _WKEPT.replace('(got is None or (', '((')),
    ('WY5b as-lived-with-no-scale', CH, _WKEPT, _WKEPT.replace('        end["warm_scale"] = sound\n', '')),
    ('WY5c the-kept-scale-on-a-path-worked-out-again', CH, _WKEPT, _WKEPT.replace('        out, end = _replay_walk(rows, days, through, lived=True)\n', '')),
    ('WY5d a-kept-scale-that-is-none-believed', CH, _WKEPT, _WKEPT.replace('    sound = _scale(kept)\n', '    sound = kept if isinstance(kept, dict) and kept else None\n')),
    ('WLV1 lived-rows-walked-as-the-owners', CH, _WLIVED, _WLIVED.replace('if lived and d in LEVEL', 'if False and d in LEVEL')),
    ('WLV2 every-walk-takes-warmth-as-lived', CH, _WLIVED, _WLIVED.replace('if lived and d in LEVEL', 'if d in LEVEL')),
    ('WLV3 every-dial-as-lived', CH, _WLIVED, _WLIVED.replace('if lived and d in LEVEL', 'if lived')),
    ('WLV4 kept-move-keeps-its-old-rule', CH, _WLROW, _WLROW.replace('{**r, "rule": RULE_VERSION, "kept": _rule_of({"rule": r.get("kept")}, absent=_rule_of(r)),', '{**r,')),
    ('WLV5 kept-move-not-marked', CH, _WLROW, _WLROW.replace(' "kept": _rule_of({"rule": r.get("kept")}, absent=_rule_of(r)),', '')),
    ('WLV5b kept-names-the-rule-that-last-kept-it', CH, _WLROW, _WLROW.replace('_rule_of({"rule": r.get("kept")}, absent=_rule_of(r))', '_rule_of(r)')),
    ('WLV5c a-junk-kept-read-as-rule-1', CH, _WLROW, _WLROW.replace('_rule_of({"rule": r.get("kept")}, absent=_rule_of(r))', '_rule_of({"rule": r.get("kept", r.get("rule"))})')),
    ('WLV6 kept-move-without-its-day', CH, _WLROW, _WLROW.replace('\n                            **({"through": read} if read else {})})', '})')),
    ('WLV7 kept-move-dropped', CH, _WLROW, ''),
    ('WLV8 as-lived-still-proposes-warmth', CH, _WLCLOSE, _WLCLOSE.replace('        if not lived:\n', '        if True:\n')),
    ('WLV9 no-scale-made-in-any-walk', CH, _WLCLOSE, _WLCLOSE.replace('        if not lived:\n', '        if False:\n')),
    ('WLV10 lived-moves-not-read', CH, _WLSTANDS, _WLSTANDS.replace('(lived and r.get("kind") == KIND_MOVE and resolve_dial(r.get("dial")) in LEVEL)', 'False')),
    ('WY6 reading-over-every-record', CH, '        return warm_reading([d for a, d in ready if a <= at])\n', '        return warm_reading([d for a, d in ready])\n'),
    ('WY7 reset-leaves-the-scale-in-replay', CH, _WYSTART, _WYSTART.replace('                scale = _set_scale(scale, reading_at(r), dials["warmth"], day)\n', '                pass\n')),
    ('WY8 a-removed-file-keeps-its-scale', CH, _WYSTART, _WYSTART.replace('            elif not lived:\n                scale = None', '            elif not lived:\n                pass')),
    ('WX4 worked-out-again-though-sound', CH, _WSOUND, _WSOUND.replace('if sound is not None or warm_reading(days) is None:', 'if warm_reading(days) is None:')),
    # not here: «old warmth moves read in every walk» (``stands`` without ``lived and``) changes nothing — ``apply`` takes a
    # move row only in the lived walk
    ('WY10 replayed-veto-is-a-setting', CH, _WYSET, _WYSET.replace('(_veto_scale(scale, row["from"], to, day, reading_at(r)) if row["kind"] == KIND_VETO\n                         else _set_scale(scale, reading_at(r), to, day))', '_set_scale(scale, reading_at(r), to, day)')),
    ('WY22 a-matched-setting-is-dropped', CH, _WYSAME, _WYSAME.replace('if d in LEVEL and kind == KIND_OWNER:', 'if False:')),
    ('WY23 any-dials-matched-setting-moves-home', CH, _WYSAME, _WYSAME.replace('if d in LEVEL and kind == KIND_OWNER:', 'if kind == KIND_OWNER:')),
    ('WY25 a-matched-veto-makes-home', CH, _WYSAME, _WYSAME.replace('if d in LEVEL and kind == KIND_OWNER:', 'if d in LEVEL:')),
    ('WY26 a-matched-settings-row-is-dropped', CH, _WMATCH, _WMATCH.replace('                    out.append({**{k: v for k, v in r.items() if k not in ("of", "of_to")}, "dial": d, "to": to,\n                                "from": to})\n', '')),
    ('WY27 a-matched-setting-not-dated', CH, _WMATCH, _WMATCH.replace('                    if day:\n                        changed[d] = day\n', '')),
    ('WY28 a-matched-settings-row-keeps-its-old-from', CH, _WMATCH, _WMATCH.replace('"dial": d, "to": to,\n                                "from": to})', '"dial": d, "to": to})')),
    ('WY24 a-matched-setting-reads-no-reading', CH, _WMATCH, _WMATCH.replace('_set_scale(scale, reading_at(r), to, day)', '_set_scale(scale, None, to, day)')),
    ('WY11 replayed-setting-is-a-veto', CH, _WYSET, _WYSET.replace('if row["kind"] == KIND_VETO', 'if True')),
    ('WY12 replayed-veto-way-turned', CH, _WYSET, _WYSET.replace('_veto_scale(scale, row["from"], to, day, reading_at(r))', '_veto_scale(scale, to, row["from"], day, reading_at(r))')),
    ('WY12b replayed-veto-reads-no-reading', CH, _WYSET, _WYSET.replace('_veto_scale(scale, row["from"], to, day, reading_at(r))', '_veto_scale(scale, row["from"], to, day, None)')),
    ('WY13 replayed-setting-leaves-the-scale', CH, _WYSET, _WYSET.replace('            if d in LEVEL:\n', '            if False:\n')),
    ('WY14 any-dials-setting-anchors-in-replay', CH, _WYSET, _WYSET.replace('            if d in LEVEL:\n', '            if True:\n')),
    ('WY15 no-scale-made-in-replay', CH, '        scale = _close_scale(seen, {"dials": dials, "warm_scale": scale}, done)\n', ''),
    ('WY16 replay-proposes-without-the-scale', CH, '{"dials": dials, "pins": pins, "changed": changed, "warm_scale": scale}, out, done):', '{"dials": dials, "pins": pins, "changed": changed}, out, done):'),
    ('WY17 replay-returns-no-scale', CH, '    return out, {"dials": dials, "pins": pins, "changed": changed, "warm_scale": scale}\n', '    return out, {"dials": dials, "pins": pins, "changed": changed, "warm_scale": None}\n'),
    ('WY18 replay-not-handed-the-kept-scale', CH, '                                    kept=_scale(state.get("warm_scale"), _mood_day(now)))', '                                    kept=None)'),
    ('WY19 replay-keeps-a-scale-from-the-future', CH, '                                    kept=_scale(state.get("warm_scale"), _mood_day(now)))', '                                    kept=_scale(state.get("warm_scale")))'),
    ('WY20 replayed-scale-not-written', CH, '            state["warm_scale"] = end["warm_scale"]\n', ''),
    # the views
    ('WW1 view-without-the-reading', CH, '    if reading is not None:\n        said += (f" Now: of the', '    if False:\n        said += (f" Now: of the'),
    ('WW2 view-without-the-centre', CH, '    if scale is not None:\n        said += (f" My scale is centred on', '    if False:\n        said += (f" My scale is centred on'),
    ('WW3 view-shows-the-pool-as-a-reading', CH, 'pool, reading, scale = warm_pool(ordered), warm_reading(ordered), _scale(state.get("warm_scale"))', 'pool, reading, scale = warm_pool(ordered), dict(warm_pool(ordered), share=0.0), _scale(state.get("warm_scale"))'),
    ('WW4 view-leaves-at-ten-points', CH, _WVIEW, _WVIEW.replace('{pts(u1 + m)} points above', '{pts(u1)} points above')),
    ('WW4b view-leaves-down-at-ten', CH, _WVIEW, _WVIEW.replace('{pts(d1 + m)} below it', '{pts(d1)} below it')),
    ('WW4c view-second-steps-swapped', CH, _WVIEW, _WVIEW.replace('{pts(u2 + m)} above, or {pts(d2 + m)} below)', '{pts(d2 + m)} above, or {pts(u2 + m)} below)')),
    ('WW4d view-returns-at-ten', CH, _WVIEW, _WVIEW.replace('within {pts(u1 - m)} points', 'within {pts(u1)} points')),
    ('WW4e view-second-returns-swapped', CH, _WVIEW, _WVIEW.replace('(within {pts(u2 - m)} above or "\n            f"{pts(d2 - m)} below', '(within {pts(d2 - m)} above or "\n            f"{pts(u2 - m)} below')),
    ('WW10 view-silent-about-the-quiet-side', CH, _WVQ, _WVQ.replace('        if scale.get("quiet"):\n', '        if False:\n')),
    ('WW11 view-names-the-other-side', CH, _WVQ, _WVQ.replace("'warmer' if scale['quiet'] > 0 else 'drier'", "'drier' if scale['quiet'] > 0 else 'warmer'")),
    ('WW12 view-band-without-the-margin', CH, _WVQB, _WVQB.replace('c - d1 + m', 'c - d1').replace('c + u1 - m', 'c + u1')),
    ('WW13 view-band-under-zero', CH, _WVQB, _WVQB.replace('max(0.0, c - d1 + m)', '(c - d1 + m)')),
    ('WW14 view-band-over-a-hundred', CH, _WVQB, _WVQB.replace('min(1.0, c + u1 - m)', '(c + u1 - m)')),
    ('WW15 reset-says-the-days-no-longer-count-for-warmth', CH, _WRESETW, '        said += "; the days before today no longer count toward a move"\n'),
    ('WW16 mirror-says-three-weeks-for-every-signal', LP, 'talk to me as the share of warm messages over my last month, on a scale of my own), and when it "', 'talk to me against the last three weeks), and when it "'),
    ('WW5 view-without-warmth', CH, 'for a step up and a step down. " + warmth_words(state, _days_until(home)) + " Directness from how my "', 'for a step up and a step down. " + " Directness from how my "'),
    ('WW6 line-carries-the-numbers', CH, '    text = (f"character: «{s}» ({describe(state[\'dials\'])}; three dials', '    text = (f"character: «{s}» ({describe(state[\'dials\'])}; my scale is centred on {(state.get(\'warm_scale\') or {}).get(\'centre\', 0):.0%}; three dials'),
    ('WW7 log-line-warmth-by-standing', CH, '            if dial in LEVEL:\n                # rule 6: no day pulls warmth', '            if False:\n                # rule 6: no day pulls warmth'),
    ('WW8 log-line-reads-later-days', CH, '                ordered = [d for d in _by_date(days) if str(d.get("date")) <= date]\n                pool, reading', '                ordered = _by_date(days)\n                pool, reading'),
    ('WW9 view-reads-no-days', CH, 'warmth_words(state, _days_until(home))', 'warmth_words(state, [])'),
    # the hold (operator's switch, kept)
    ('HD1 warmth-held', CH, 'RULE_HELD = ()', 'RULE_HELD = ("warmth",)'),
    ('HD2 hold-not-read', CH, '        if dial in state.get("pins", []) or dial in RULE_HELD:', '        if dial in state.get("pins", []):'),
    ('HD3 view-silent-on-a-hold', CH, '    if RULE_HELD:\n        _held', '    if False:\n        _held'),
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
