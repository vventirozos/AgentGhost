#!/usr/bin/env python3
"""§4XN battery — the mood / tone / correction fixes of the review of 2026-12-12 (rows read under the failure
mark, every wall blind, reactions never silenced by the lean, a level belongs to its mood, the way in to the
correction judge, the shade handed back, the tone line with a manner, journal rows as dated).
Each mutant runs in its OWN copy of src/ outside the repo (PYTHONPATH points at the copy): the real src/ is never
mutated. No-op must SURVIVE, known-bad must DIE.
    python3 scripts/mutate_4xn.py [-jN] [all|check|rerun ID …]
"""
import concurrent.futures as cf
import os, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = 'src/ghost_agent/core/agent.py'
MO = 'src/ghost_agent/selfhood/mood.py'
MD = 'src/ghost_agent/selfhood/model.py'
SH = 'src/ghost_agent/selfhood/shade.py'
ST = 'src/ghost_agent/selfhood/state.py'
UC = 'src/ghost_agent/distill/user_correction.py'
IN = 'src/ghost_agent/selfhood/intent.py'
MUT = [
    ('CONTROL known-bad', A, '        return json.JSONDecoder().raw_decode(_mood_row_text(text).lstrip())[0]     # §4XN: under the mark', '        return None'),
    ('CONTROL no-op', A, 'def _mood_row_text(text) -> str:', 'def _mood_row_text(text) -> str:  # no-op'),
    # under the mark
    ('M1 json-read-with-the-mark', A, '        return json.JSONDecoder().raw_decode(_mood_row_text(text).lstrip())[0]     # §4XN: under the mark', '        return json.JSONDecoder().raw_decode(str(text or "").lstrip())[0]'),
    ('M3 row-text-strips-nothing', A, '        return _without_banner_lines(text)\n    except Exception:  # noqa: BLE001\n        return str(text or "")', '        return str(text or "")\n    except Exception:  # noqa: BLE001\n        return str(text or "")'),
    ('K10 audible-room-tiny', MO, 'AUDIBLE_EPS = 0.02', 'AUDIBLE_EPS = 0.0025'),
    ('M2 excuse-read-under-the-mark', A, '    t = str(text or "")\n    if not t.strip():\n        return False\n    try:\n        from ..tools.tool_failure import (FailureClass, _TEST_RUNNER_RE', '    t = _mood_row_text(text)\n    if not t.strip():\n        return False\n    try:\n        from ..tools.tool_failure import (FailureClass, _TEST_RUNNER_RE'),
    ('K5 inaudible-own-raised', MO, '        if m0 < first or m1 >= target or m1 <= 0:', '        if m1 >= target or m1 <= 0:'),
    ('K6 audible-leaned-rescaled', MO, '        if m0 < first or m1 >= target or m1 <= 0:', '        if m0 < first or m1 <= 0:'),
    ('K7 flat-kept-size', MO, '        target = min(m0, first + AUDIBLE_EPS * min(1.0, m0 / AUDIBLE_REF))', '        target = min(m0, first + AUDIBLE_EPS)'),
    ('K7b heavier-than-own', MO, '        target = min(m0, first + AUDIBLE_EPS * min(1.0, m0 / AUDIBLE_REF))', '        target = first + AUDIBLE_EPS * min(1.0, m0 / AUDIBLE_REF)'),
    ('K8 kept-under-the-threshold', MO, '        target = min(m0, first + AUDIBLE_EPS * min(1.0, m0 / AUDIBLE_REF))', '        target = min(m0, first - 0.01)'),
    ('S14 cut-pride-marked-heard', A, '                            shade_heard=("" if _unanswered else _shade_heard))', '                            shade_heard=_shade_heard)'),
    ('S15 pride-never-heard', A, '                            shade_heard=("" if _unanswered else _shade_heard))', '                            shade_heard="")'),
    ('S16 hand-back-behind-the-gate', A, '            mood_shade_hand_back(self.context, str(req_id or ""), cut=_unanswered)\n            if mood_moves_on_this_request(self.context):', '            if mood_moves_on_this_request(self.context):\n                mood_shade_hand_back(self.context, str(req_id or ""), cut=_unanswered)\n            if mood_moves_on_this_request(self.context):'),
    ('H0 warmth-not-held', 'src/ghost_agent/selfhood/character.py', 'RULE_HELD = ("warmth",)', 'RULE_HELD = ()'),
    ('H0b humour-held-too', 'src/ghost_agent/selfhood/character.py', 'RULE_HELD = ("warmth",)', 'RULE_HELD = ("warmth", "humour")'),
    ('H0c hold-not-read', 'src/ghost_agent/selfhood/character.py', '        if dial in state.get("pins", []) or dial in RULE_HELD:', '        if dial in state.get("pins", []):'),
    ('H0d view-silent-on-the-hold', 'src/ghost_agent/selfhood/character.py', '    if RULE_HELD:\n        _held', '    if False:\n        _held'),
    # walls
    ('W1 three-codes-only', A, 'MOOD_BLIND_REASONS = frozenset({"untrusted_content", "owner_data_blocked", "owner_only"}) | _WHO_MAY_ACT_REASONS', 'MOOD_BLIND_REASONS = frozenset({"untrusted_content", "owner_data_blocked", "owner_only"})'),
    ('W2 every-reason-blind', A, '    return str(getattr(m.get("content"), "reason_code", "") or "") in MOOD_BLIND_REASONS', '    return bool(str(getattr(m.get("content"), "reason_code", "") or ""))'),
    # audible
    ('K1 lean-may-silence', MD, '            return M.keep_audible(ev, _C.lean(ev, _C.lean_dials(home)))', '            return _C.lean(ev, _C.lean_dials(home))'),
    ('K2 every-kind-kept', MO, '        if own is None or leaned is None or leaned is own or getattr(own, "kind", "") not in AUDIBLE_ALONE_KINDS:', '        if own is None or leaned is None or leaned is own:'),
    ('K3 return-not-kept', MO, 'AUDIBLE_ALONE_KINDS = ("thumb_up", "thumb_down", "correction", "return")', 'AUDIBLE_ALONE_KINDS = ("thumb_up", "thumb_down", "correction")'),
    ('K4 thumb-up-not-kept', MO, 'AUDIBLE_ALONE_KINDS = ("thumb_up", "thumb_down", "correction", "return")', 'AUDIBLE_ALONE_KINDS = ("thumb_down", "correction", "return")'),
    ('K9 only-p-scaled', MO, '        return dataclasses.replace(leaned, dp=round(leaned.dp * k, 4), de=round(leaned.de * k, 4))', '        return dataclasses.replace(leaned, dp=round(leaned.dp * k, 4))'),
    # level across moods
    ('H1 held-level-crosses', MO, '        if not was or was == NEUTRAL or kept != was:\n            n = raw', '        if False:\n            n = raw'),
    ('H2 held-level-never-kept', MO, '        if not was or was == NEUTRAL or kept != was:\n            n = raw', '        if True:\n            n = raw'),
    ('H3 curious-loses-its-level', MO, '        was = _CURIOUS_BASE if held_label == CURIOUS else held_label', '        was = held_label'),
    # correction entrance
    ('C1 phrase-inside-unwired', UC, '            or correction_phrase_inside(current_user_text)\n', ''),
    ('C2 inside-anywhere-in-a-sentence', UC, '        if _CORRECTION_INSIDE_RE.match(t, m.end()):', '        if _CORRECTION_INSIDE_RE.search(t):'),
    ('C2b inside-bare-no-and-actually', UC, 'tuple(p for p in _CORRECTION_PHRASES if p not in _INSIDE_DROPPED)', 'tuple(_CORRECTION_PHRASES)'),
    ('C2c sentence-start-without-space', UC, '''(?<=[.!?…]['\\")\\]]))[ \\t]+|\\n\\s*")''', '''(?<=[.!?…]['\\")\\]]))[ \\t]*|\\n\\s*")'''),
    ('C2d sentence-start-after-colon', UC, '(?:(?<=[.!?…])|', '(?:(?<=[.!?…:])|'),
    ('C10 judge-skips-a-picture-request', A, '            if isinstance(content, list):         # §4XN: a request with a picture is a request (its text parts)', '            if False:'),
    ('C3 inside-scans-the-whole-message', UC, '    t = (text if isinstance(text, str) else "")[:REBUTTAL_SCAN_CHARS]\n    if not t.strip():\n        return False\n    for m in _SENTENCE_START_RE', '    t = (text if isinstance(text, str) else "")\n    if not t.strip():\n        return False\n    for m in _SENTENCE_START_RE'),
    ('C4 nomination-top-label-only', IN, '        return bool(got) and round(float(got.get("correcting") or 0.0), 4) >= CORRECTING_NOMINATE_MIN', '        return False'),
    ('C5 nomination-floor-lower', IN, 'CORRECTING_NOMINATE_MIN = 0.50', 'CORRECTING_NOMINATE_MIN = 0.40'),
    ('C6 nomination-floor-higher', IN, 'CORRECTING_NOMINATE_MIN = 0.50', 'CORRECTING_NOMINATE_MIN = 0.60'),
    ('C7 hint-row-is-the-user', A, '    while msgs and _is_loop_hint_row(msgs[-1]):\n        msgs.pop()\n    prev_assistant = prev_user = ""', '    prev_assistant = prev_user = ""'),
    ('C8 any-user-row-is-a-hint', A, '            and m["content"].lstrip().startswith("SYSTEM HINT ("))', '            and True)'),
    ('C9 hint-from-any-role', A, '    return (isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)', '    return (isinstance(m, dict) and isinstance(m.get("content"), str)'),
    # shade
    ('S1 give-back-any-shade', SH, '        if not cur or cur["shade"] != shade or (at and cur["at"] != at):', '        if not cur or (at and cur["at"] != at):'),
    ('S2 give-back-unheard', SH, '            if self._heard_at != cur["at"]:\n                return False\n            self._heard_at = None', '            self._heard_at = None'),
    ('S3 give-back-does-nothing', SH, '            self._heard_at = None\n            self._save_locked()\n        return True', '        return True'),
    ('S4 hand-back-when-answered', A, '        if not (cut and name):\n            return False', '        if not name:\n            return False'),
    ('S5 hand-back-what-it-never-took', A, '        name, at = (took if isinstance(took, tuple) else (took or "", ""))', '        name, at = (took if isinstance(took, tuple) else (took or "chastened", ""))'),
    ('S6 taken-not-noted', A, '                    _MOOD_SHADE_TAKEN[req_id] = (name, str(getattr(store, "taken_at", lambda: "")() or ""))\n', '                    pass\n'),
    ('S7 cut-with-an-answer-hands-back', A, '            _unanswered = bool(aborted) and bool(cut_unanswered)', '            _unanswered = bool(aborted)'),
    ('S8 every-turn-hands-back', A, '            _unanswered = bool(aborted) and bool(cut_unanswered)', '            _unanswered = True'),
    ('S9 record-never-hands-back', A, '            mood_shade_hand_back(self.context, str(req_id or ""), cut=_unanswered)\n            if mood', '            mood_shade_hand_back(self.context, str(req_id or ""), cut=False)\n            if mood'),
    ('S9b abort-record-never-says-unanswered', A, '                cut_unanswered=not str(partial or "").strip(),', '                cut_unanswered=False,'),
    ('S9c abort-record-reads-the-note', A, '                cut_unanswered=not str(partial or "").strip(),', '                cut_unanswered=not str(_content or "").strip(),'),
    ('S9d give-back-ignores-the-stamp', SH, '        if not cur or cur["shade"] != shade or (at and cur["at"] != at):', '        if not cur or cur["shade"] != shade:'),
    ('S9e hand-back-without-the-stamp', A, 'store.give_back(name, at=at))', 'store.give_back(name))'),
    ('S13 pride-row-replaces-the-shade', MD, '                        self.shade.journal(_shade.PROUD, "a project task finished in this turn",\n                                           now=self._now_of(now))', '                        self.shade.set(_shade.PROUD, "a project task finished in this turn", now=self._now_of(now))'),
    ('S10 pride-row-not-written', MD, '            if str(shade_heard or "") == _shade.PROUD and _name != _shade.PROUD and signals.tasks_done > 0:', '            if False:'),
    ('S11 pride-row-without-heard', MD, '            if str(shade_heard or "") == _shade.PROUD and _name != _shade.PROUD and signals.tasks_done > 0:', '            if _name != _shade.PROUD and signals.tasks_done > 0:'),
    # tone
    ('T1 manner-level-missing', MO, '            m_level = " The manner, " + ms[0].lower() + ms[1:]', '            m_level = ""'),
    ('T2 manner-level-is-the-moods', MO, "            ms = (MANNER_REMARKED_SENTENCE.get(mn, MANNER_LEVEL_SENTENCE[mn]) if remarked\n                  else MANNER_LEVEL_SENTENCE[mn])\n            m_level", "            ms = LEVEL_SENTENCE[n]\n            m_level"),
    ('T3 speak-in-the-mood-only', MO, '                + (" Speak in that mood and that manner: both" if man else " Speak in that mood: it")', '                + " Speak in that mood: it"'),
    ('T4 tone-block-fails-silently', A, '        logger.warning("mood tone block failed (%s: %s) — this reply hears no mood", type(_e).__name__, _e)', '        pass'),
    # journal rows
    ('J1 decay-row-as-read', ST, '        self._append_history_locked(self._as_at(stored, cur, cur.set_at), M.KIND_DECAY, prev=self._describe(base))', '        self._append_history_locked(cur, M.KIND_DECAY, prev=self._describe(base))'),
    ('J2 stored-pair-as-dated', ST, '            import dataclasses\n            return dataclasses.replace(row, p=p, e=e)', '            row.p, row.e = p, e\n            return row'),
]
PINS = ["tests/test_4xn_mood_fixes.py", "tests/test_4tc_mood_hooks.py", "tests/test_4tc_tone_line.py",
        "tests/test_4ua_character_mood_tone.py", "tests/test_4ve_intent_reading.py", "tests/test_4uw_mood_fixes.py",
        "tests/test_4tx_mood_review.py", "tests/test_4vt_correction_judge.py", "tests/test_4xn_character.py"]
PY = os.environ.get("GHOST_TEST_PYTHON") or sys.executable


def _run(m, base):
    lab, f, old, new = m
    tree = tempfile.mkdtemp(prefix="mut4xn-", dir=base)
    try:
        shutil.copytree(os.path.join(ROOT, "src"), os.path.join(tree, "src"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        p = os.path.join(tree, f)
        s = open(p).read()
        open(p, "w").write(s.replace(old, new, 1))
        env = dict(os.environ, PYTHONPATH=os.path.join(tree, "src"), PYTHONDONTWRITEBYTECODE="1",
                   GHOST_API_KEY="x", GHOST_HOME=tempfile.mkdtemp(prefix="gh-", dir=tree))
        env.pop("FORCE_COLOR", None)
        r = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *PINS], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=900)
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        first = next((ln for ln in r.stdout.splitlines() if ln.startswith("FAILED") or ln.startswith("ERROR")), "")
        return lab, r.returncode, tail, first
    finally:
        shutil.rmtree(tree, ignore_errors=True)


def main():
    args = sys.argv[1:] or ["all"]
    workers = 6
    if args[0].startswith("-j"):
        workers = int(args[0][2:]); args = args[1:] or ["all"]
    originals = {f: open(os.path.join(ROOT, f)).read() for f in sorted({m[1] for m in MUT})}
    bad = [(lab, originals[f].count(old)) for lab, f, old, new in MUT if originals[f].count(old) != 1]
    if args[0] == "check" or bad:
        print("anchors:", "OK" if not bad else bad); sys.exit(1 if bad else 0)
    want = set(args[1:])
    batch = [m for m in MUT if m[0].split(" ")[0] in want or m[0].startswith("CONTROL")] if args[0] == "rerun" else MUT
    base = tempfile.mkdtemp(prefix="battery4xl-")
    killed = survived = 0
    wrong = []
    with cf.ThreadPoolExecutor(workers) as ex:
        for lab, rc, tail, first in ex.map(lambda m: _run(m, base), batch):
            dead = rc == 1
            if rc not in (0, 1):
                wrong.append(f"{lab}: pytest exit {rc} ({tail})")
            if lab == "CONTROL no-op":
                if dead:
                    wrong.append(f"no-op control DIED: {first or tail}")
                print(f"{'ok ' if not dead else 'BAD'} {lab}: {'survived' if not dead else 'died'}")
                continue
            killed += dead; survived += (not dead)
            print(f"{'KILLED  ' if dead else 'SURVIVED'} {lab}  {first[:150] if dead else tail}")
    shutil.rmtree(base, ignore_errors=True)
    n = len([m for m in batch if m[0] != "CONTROL no-op"])
    print(f"\n{killed}/{n} killed, {survived} survived" + ("".join("\n  " + w for w in wrong)))
    sys.exit(1 if (survived or wrong) else 0)


if __name__ == "__main__":
    main()
