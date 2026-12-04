#!/usr/bin/env python3
r"""§4VT battery — the correction judge's ruling is read (`distill/user_correction.adjudication_ruling` and its use
in `core/agent._adjudicate_correction`): `Verifier._call_llm` returns the judge's JSON already parsed.
Coverage-selected, parallel (scripts/battery_cov.py); the real src/ is never mutated. A no-op control must
SURVIVE, a known-bad control must DIE.      python3 scripts/mutate_4vt.py [-jN] [all|rerun M1 M2 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UC = "src/ghost_agent/distill/user_correction.py"
AG = "src/ghost_agent/core/agent.py"
MUT = [
    ('CONTROL no-op', UC, 'def adjudication_ruling(result) -> Optional[bool]:', 'def adjudication_ruling(result) -> Optional[bool]:  # no-op'),
    ('CONTROL known-bad', AG, '        return adjudication_ruling(result)', '        return None'),
    ('J1 parsed-object-unread', UC, '    return _ruling_of(result)', '    return None'),
    ('J2 chat-shape-unread', UC, '            return parse_adjudication(str(result["choices"][0].get("message", {}).get("content", "") or ""))', '            return None'),
    ('J3 old-reading', UC, '    if isinstance(result.get("choices"), list):', '    if True:'),
    ('J4 empty-raises-or-rules', UC, '    if not isinstance(result, dict) or not result:\n        return None\n    if isinstance(result.get("choices"), list):', '    if not isinstance(result, dict):\n        return True\n    if isinstance(result.get("choices"), list):'),
    ('J5 chat-with-no-choices-raises', UC, '        except Exception:  # noqa: BLE001\n            return None\n    return _ruling_of(result)', '        except ZeroDivisionError:  # noqa: BLE001\n            return None\n    return _ruling_of(result)'),
    ('J6 nested-searched-as-text', UC, '    return _ruling_of(result)', '    import json as _j\n    return parse_adjudication(_j.dumps(result))'),
    ('J7 two-verdicts-rule', UC, '    if len(hits) != 1 or not isinstance(hits[0], bool) or sum(isinstance(v, bool) for v in obj.values()) != 1:', '    if len(hits) != 1 or not isinstance(hits[0], bool):'),
    ('J8 string-true-rules', UC, '        return val if isinstance(val, bool) else None', '        return bool(val)'),
    ('J9 ruling-inverted', AG, '            if _contradicts is True:\n                from ..selfhood.mood import KIND_CORRECTION', '            if _contradicts is False:\n                from ..selfhood.mood import KIND_CORRECTION'),
    ('J10 no-passed-on-as-none', AG, '                messages, last_user_content, contradicts=_contradicts)\n        except Exception as e:  # noqa: BLE001 — bookkeeping never breaks anything', '                messages, last_user_content, contradicts=(_contradicts or None))\n        except Exception as e:  # noqa: BLE001 — bookkeeping never breaks anything'),
]
FORCE: dict = {}
ONLY: dict = {}
PINS = ["tests/test_4vt_correction_judge.py", "tests/test_4us_mood_visible.py", "tests/test_4uw_mood_fixes.py",
        "tests/test_4tc_mood_hooks.py", "tests/test_4nf_pipeline.py"]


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
