"""§4XP P5: `_run_internal_turn` split — the generation (`_turn_generate`) and the final-reply handling
(`_turn_final_reply`) moved VERBATIM into methods. The hand-over must be exact: every name the call site passes is
unpacked, every name the phase writes back is copied back, and the sets still cover bytecode liveness."""
from __future__ import annotations

import ast
import inspect
import re
import subprocess
import sys
from pathlib import Path

import pytest

from ghost_agent.core import agent as A

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("_turn_generate", "_turn_final_reply")
_TREE = ast.parse(inspect.getsource(A))


def _fn(name):
    return next(n for n in ast.walk(_TREE) if isinstance(n, ast.AsyncFunctionDef) and n.name == name)


def _call_site(name):
    """(names passed into _ts, extra names set on _ts, names copied back) at the one call of the phase."""
    rit = _fn("_run_internal_turn")
    calls = [n for n in ast.walk(rit) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == name]
    assert len(calls) == 1, (name, len(calls))
    tries = [n for n in ast.walk(rit) if isinstance(n, ast.Try)
             and any(c in ast.walk(n) for c in calls) and n.finalbody
             and all(c not in ast.walk(x) for x in n.finalbody for c in calls)]
    t = min(tries, key=lambda n: n.end_lineno - n.lineno)
    body = next(i for i, st in enumerate(_parent_body(rit, t)) if st is t)
    stmts = _parent_body(rit, t)
    passed = next(st for st in reversed(stmts[:body]) if isinstance(st, ast.Assign)
                  and getattr(st.targets[0], "id", "") == "_ts")
    passed = {k.arg for k in passed.value.keywords}
    extra = {n.targets[0].attr for st in stmts[:body] for n in ast.walk(st)
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute)
             and getattr(n.targets[0].value, "id", "") == "_ts"}
    back = {n.targets[0].id for n in ast.walk(ast.Module(body=t.finalbody, type_ignores=[]))
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Attribute)
            and getattr(n.value.value, "id", "") == "_ts"}
    return passed, extra, back


def _parent_body(root, node):
    for n in ast.walk(root):
        for f in ("body", "orelse", "finalbody"):
            b = getattr(n, f, None)
            if isinstance(b, list) and node in b:
                return b
    raise AssertionError("no parent body")


def _phase_sides(name):
    fn = _fn(name)
    unpacked = {st.targets[0].id for st in fn.body if isinstance(st, ast.Assign)
                and isinstance(st.value, ast.Attribute) and getattr(st.value.value, "id", "") == "_ts"}
    maybe = {st.body[0].targets[0].id for st in fn.body if isinstance(st, ast.If)
             and ast.unparse(st.test).startswith("hasattr(_ts,")}
    tr = fn.body[-1]
    assert isinstance(tr, ast.Try) and tr.finalbody, "the phase must hand back in a finally"
    loop = next(n for n in tr.finalbody if isinstance(n, ast.For))
    written = set(ast.literal_eval(loop.iter))
    assert ast.unparse(loop.body[0].body[0]) == "setattr(_ts, _n, _loc[_n])"
    return unpacked, maybe, written


@pytest.mark.parametrize("name", PHASES)
def test_the_hand_over_is_symmetric(name):
    passed, extra, back = _call_site(name)
    unpacked, maybe, written = _phase_sides(name)
    assert unpacked == passed                         # every name passed is unpacked, and nothing else
    assert maybe == extra                             # the conditional ones (`_tap`) both ways
    assert back <= written | {"_tap"} and written - {"_tap"} <= back   # every name written back is copied back
    assert (written - {"_tap"}) <= passed             # … and was passed in, so `_ts` always holds it


def test_the_tap_crosses_from_the_generation_to_the_final_reply():
    """`_turn_final_reply` reads `locals().get("_tap")` (the queued-message tap the generation made) — a name
    bytecode liveness cannot see. The generation hands it back, the final reply gets it when it exists."""
    assert "_tap" in _phase_sides("_turn_generate")[2]
    assert "_tap" in _phase_sides("_turn_final_reply")[1]
    reads = [n for n in ast.walk(_fn("_turn_final_reply")) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == "locals().get" and n.args and getattr(n.args[0], "value", None) == "_tap"]
    assert len(reads) == 1


def test_the_turn_method_is_under_a_thousand_lines():
    fn = _fn("_run_internal_turn")
    assert fn.end_lineno - fn.lineno < 1000


def _liveness(start, end):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "liveness_4b.py"), "--func", "_run_internal_turn",
                        "--start", str(start), "--end", str(end)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
    m = re.search(r"INPUTS \(\d+\)[^\n]*\n((?:  [^\n]*\n)+)", r.stdout)
    return {x.strip() for x in m.group(1).replace("\n", ",").split(",") if x.strip()}


@pytest.mark.parametrize("name", PHASES)
def test_the_call_site_still_passes_everything_live_at_it(name):
    """The phase's call (the `_ts = …` line through the copy-back) replaced the region: whatever is live into
    that span today must be passed in — a name a later edit makes live is caught here."""
    rit = _fn("_run_internal_turn")
    passed, extra, _ = _call_site(name)
    call = next(n for n in ast.walk(rit) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == name)
    ts = max((n for n in ast.walk(rit) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_ts"
              and n.lineno < call.lineno), key=lambda n: n.lineno)
    live = _liveness(ts.lineno + 1, call.lineno)                # after `_ts` is built: what the phase must see
    live -= {"self", "rs", "_ts"}
    phase_reads = {n.id for n in ast.walk(_fn(name)) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert (live & phase_reads) <= passed | extra, sorted((live & phase_reads) - passed - extra)


#: dynamic reads a phase may make, by the name they read — each one checked by hand: `reasoning_content` is an input
#: written back; `_tap` is handed across explicitly (test above). Any other would read a name liveness cannot see.
_DYNAMIC_READS = {"_turn_generate": set(), "_turn_final_reply": {"_tap"}}


@pytest.mark.parametrize("name", PHASES)
def test_no_other_dynamic_name_read_inside_a_phase(name):
    """Review r1 N3: `locals()` / `vars()` / `dir()` / `eval` inside a phase read names bytecode liveness does not
    see. The allowed ones are listed; a new one must be handed across like `_tap` and listed here."""
    fn = _fn(name)
    found = set()
    via_get = {id(c.func.value) for c in ast.walk(fn) if isinstance(c, ast.Call)
               and ast.unparse(c.func) == "locals().get"}
    handover = {id(n) for x in fn.body[-1].finalbody for n in ast.walk(x)}     # the phase's own write-back
    for n in ast.walk(fn):
        if not isinstance(n, ast.Call):
            continue
        if getattr(n.func, "id", "") in ("vars", "dir", "eval", "exec", "globals"):
            found.add(ast.unparse(n))
        elif ast.unparse(n.func) == "locals().get":
            found.add(n.args[0].value)
        elif getattr(n.func, "id", "") == "locals" and id(n) not in via_get | handover:
            found.add("locals()")
    assert found == _DYNAMIC_READS[name], found
