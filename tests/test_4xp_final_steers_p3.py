"""§4XP P3/P4: the arbiter is the only thing that decides the final-reply steers. The old inline blocks were
deleted in P4; what they did in every scenario below was recorded while they ran (tests/data/4xp_old_blocks_golden.json,
written with GHOST_STEER_ARBITER=0 on the P3 tree) and the arbiter must reproduce it exactly. It can be re-recorded
only from that tree (kept outside the repo, ~/Data/AI/Data/system/backups/4xp-pre-p4/, with the writer test)."""
from __future__ import annotations

import json

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import final_steers as FS
from tests.test_4xp_final_steers_p0 import CASES

DRAWS = "import * as THREE from 'three';\nconst r = new THREE.WebGLRenderer();\n"
LOOK_TOOLS = ("file_system", "browser", "vision_analysis", "run")
_REAL_LOG = A.pretty_log

SCENARIOS = {k: (c["script"], c["request"], c.get("tools", ("web_search",))) for k, c in CASES.items()}
SCENARIOS.update({
    "tail_carry": ([("say", "Kos has about 33,000 people. Next, I'll look up the weather there."),
                    ("say", "That is the population."), ("say", "x")], "how many people live on Kos?",
                   ("web_search",)),
    "announced_then_promise": ([("say", "I'll start by searching the web for the latest figures."),
                                ("call", "web_search", {"query": "gdp"}),
                                ("say", "Found the page. I will now summarise it for you."), ("say", "x")],
                               "what are the latest GDP figures?", ("web_search",)),
    "plain": ([("say", "Kos is an island in the Dodecanese."), ("say", "x")], "what is Kos?", ("web_search",)),
    "member_notify": (CASES["notify"]["script"], CASES["notify"]["request"], ("web_search",), "member"),
    "member_image": (CASES["image_markdown"]["script"], CASES["image_markdown"]["request"], ("web_search",), "member"),
    "deadline_look": ([("call", "file_system", {"operation": "write", "path": "game.js", "content": "x"}),
                       ("say", "Built game.js."), ("say", "ok"), ("say", "x")],
                      "build me a small 3D scene in game.js", LOOK_TOOLS, "owner", 500.0),
    "look": ([("call", "file_system", {"operation": "write", "path": "game.js", "content": "x"}),
              ("say", "Built game.js."), ("say", "ok"), ("say", "x")], "build me a small 3D scene in game.js",
             LOOK_TOOLS),
})


async def _drive(monkeypatch, tmp_path, name, mode="1"):
    from tests import test_4kv_slack12_fixes as K
    sbx = tmp_path / f"sbx{mode}"
    sbx.mkdir(exist_ok=True)
    (sbx / "game.js").write_text(DRAWS)
    monkeypatch.setattr(A.GhostAgent, "_scoped_sandbox_for", lambda self, pid: str(sbx))
    script, request, tools, *rest = SCENARIOS[name]
    role = rest[0] if rest else "owner"
    if len(rest) > 1:                                    # a client deadline: seconds left
        monkeypatch.setattr(A._glog, "request_remaining_s", lambda rid, _s=rest[1]: _s)
        monkeypatch.setattr(A._glog, "request_deadline_s", lambda rid, _s=rest[1]: _s)
    monkeypatch.setattr(A, "pretty_log", _REAL_LOG)      # one capture per drive, never chained
    return await K._drive(monkeypatch, tmp_path / mode, list(script), request=request, tools=tools, role=role)


def _view(model):
    return [json.dumps([{k: m.get(k) for k in ("role", "content")} for m in p["messages"]], default=str)
            for p in model.payloads]


def _kinds(logged):
    return [c.split(" · ")[0] for t, c, _ in logged if t == "Final Steer" and " · turn " in c]


_EXPECT = {"deadline_look": ("look", False), "member_notify": ("notify", False),
           "member_image": ("image_markdown", True), "look": ("look", True), "plain": (None, False)}


@pytest.mark.parametrize("name", sorted(_EXPECT))
async def test_the_scenarios_that_must_and_must_not_fire(monkeypatch, tmp_path, name):
    _, _, logged, _, agent = await _drive(monkeypatch, tmp_path, name)
    k, fires = _EXPECT[name]
    if k is None:
        assert _kinds(logged) == []
    else:
        assert (k in _kinds(logged)) == fires, (name, _kinds(logged))
    if name == "look":
        assert list(agent._look_steered_reqs.values()) == [True]


@pytest.mark.parametrize("kind", FS.FINAL_STEER_KINDS)
async def test_nothing_but_the_arbiter_steers(monkeypatch, tmp_path, kind):
    """The arbiter declines a steer: then nothing fires — no other code path in the loop can steer (the P3 guards
    proved the same for the old blocks; P4 deleted them)."""
    monkeypatch.setitem(FS.STEERS, kind, lambda f, latch: None)
    _, model, logged, _, _ = await _drive(monkeypatch, tmp_path, kind)
    assert _kinds(logged) == []
    assert not any(t in _OLD_LOG_TITLES for t, _, _ in logged)   # no steer's own log line either


@pytest.mark.parametrize("stage_kind", ["notify", "meta_task"])
async def test_an_arbiter_that_raises_lets_the_reply_go_on_unsteered(monkeypatch, tmp_path, stage_kind):
    def boom(f, latch):
        raise RuntimeError("arbiter bug")
    first = "announced_work" if stage_kind == "notify" else "meta_task"
    monkeypatch.setitem(FS.STEERS, first, boom)
    final, model, logged, _, _ = await _drive(monkeypatch, tmp_path, stage_kind)
    assert _kinds(logged) == [] and final
    assert not any(t in _OLD_LOG_TITLES for t, _, _ in logged)
    warn = [(c, lv) for t, c, lv in logged if t == "Final Steer"]
    assert warn and "arbiter failed (RuntimeError: arbiter bug)" in warn[0][0] and warn[0][1] == A.Icons.WARN


async def test_one_latch_object_per_request_rides_the_turn_state(monkeypatch, tmp_path):
    """§4XP P4: the four once-flags are one `Latch`, created once per request and carried turn to turn — a second
    request gets a fresh one (the notify steer fires again there)."""
    seen = []
    real = FS.arbitrate

    async def spy(facts, latch, stage=FS.STAGE_REPLY):
        seen.append(latch)
        return await real(facts, latch, stage)
    monkeypatch.setattr(FS, "arbitrate", spy)
    _, _, logged, _, _ = await _drive(monkeypatch, tmp_path, "notify")
    assert _kinds(logged) == ["notify"] and len({id(x) for x in seen}) == 1 and seen[0].notify_fired
    first = seen[0]
    seen.clear()
    (tmp_path / "again").mkdir()
    _, _, logged, _, _ = await _drive(monkeypatch, tmp_path / "again", "notify")
    assert _kinds(logged) == ["notify"] and seen and all(x is not first for x in seen)


def test_the_apply_step_matches_each_old_block_shape():
    msgs = []
    draft = {"role": "assistant", "content": "d"}
    out = A._final_steer_apply(FS.Proposal("announced_work", "T", carry="kept"), msgs, draft, "before", None)
    assert out == "before\n\nkept" and msgs == [draft, {"role": "user", "content": "T"}]
    msgs = []
    out = A._final_steer_apply(FS.Proposal("meta_task", "R", keep_draft=False), msgs, draft, "", None)
    assert out == "" and msgs == [{"role": "user", "content": "R"}]


# --- golden record of the OLD blocks ------------------------------------------------------------------------
# Written ONCE from the old inline blocks (P3 tree, GHOST_STEER_ARBITER=0, twice, byte-identical) before P4 deleted
# them. Never regenerate it from this tree: it would record the arbiter against itself. A deliberate policy change
# (§4XP P7) edits the affected entry by hand, with the reason in the journal.

GOLDEN = __import__("pathlib").Path(__file__).parent / "data" / "4xp_old_blocks_golden.json"
_OLD_LOG_TITLES = {"Turn Budget", "Notify Guard", "Agent Parser", "Pending-Promise Guard", "Look Steer",
                   "Checklist Nudge"}


def golden_of(final, model, logged):
    """What the steers did, in a form that does not depend on the clock: for each payload after the first, its last
    messages (state updates left out); the reply; the Final Steer kinds; the old log lines."""
    steps = []
    for p in model.payloads[1:]:
        rows = [{"role": m.get("role"), "content": str(m.get("content"))} for m in p["messages"]
                if m.get("role") != "system"
                and not str(m.get("content") or "").lstrip().startswith("<system_state_update>")]
        steps.append(rows[-3:])
    return {"steps": steps, "final": final, "kinds": _kinds(logged),
            "old_logs": [[t, c] for t, c, _ in logged if t in _OLD_LOG_TITLES]}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
async def test_the_arbiter_reproduces_the_old_blocks_golden_record(monkeypatch, tmp_path, name):
    """The old inline blocks are gone (P4); what they did for each scenario was recorded while they ran
    (tests/data/4xp_old_blocks_golden.json). The arbiter must reproduce it exactly."""
    final, model, logged, _, _ = await _drive(monkeypatch, tmp_path, name)
    assert golden_of(final, model, logged) == json.loads(GOLDEN.read_text())[name]
