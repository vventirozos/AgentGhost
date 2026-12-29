"""§5BH — a 👍 takes a 👎 or a correction back from the episode as well, and nothing else."""
import types

import pytest

from ghost_agent.core import feedback as F
from ghost_agent.core.agent import GhostAgent
from ghost_agent.distill.collector import TrajectoryCollector
from ghost_agent.distill.schema import Trajectory
from ghost_agent.memory import episodes as E
from ghost_agent.selfhood import SelfModel

ASK = "convert the ferry timetable for Kos to csv"


@pytest.fixture
def w(tmp_path):
    em = E.EpisodicMemory(tmp_path)
    col = TrajectoryCollector(root=tmp_path / "trajectories", session_id="s")
    ctx = types.SimpleNamespace(trajectory_collector=col, self_model=SelfModel(tmp_path / "selfhood"), episodic_memory=em,
                                profile_memory=None, _recent_trajectories_for_correction={}, simulated=False)
    agent = types.SimpleNamespace(context=ctx)
    agent._relabel_episode = lambda *a, **k: GhostAgent._relabel_episode(agent, *a, **k)

    def turn(rid, success=True):
        col.append(Trajectory(session_id=rid, user_request=ASK, final_response="done", extra={"req_id": rid},
                              outcome="passed" if success else "failed"))
        em.record_episode(ASK, actions=[{"tool": "execute", "args": {}, "result": "ok", "success": success}],
                          outcome="wrote kos.csv", success=success, req_id=rid)

    def episode(rid):
        e = next(e for e in em.get_recent_episodes(9) if e["req_id"] == rid)
        return bool(e["outcome_success"]), e["outcome"]
    return types.SimpleNamespace(turn=turn, episode=episode, em=em, agent=agent,
                                 thumb=lambda rid, sig: F.apply_human_label(agent, rid, sig, source="web"),
                                 correct=lambda: agent._relabel_episode("", E.MARK_CORRECTION, trigger=ASK))


@pytest.mark.parametrize("marks", [["thumb"], ["correct"], ["thumb", "correct"], ["correct", "thumb", "correct"]])
def test_a_thumb_up_takes_the_owners_own_marks_back(w, marks):
    """Fails where a slip of the thumb left the episode "FAILURE [the owner marked this answer wrong]" for good."""
    w.turn("r1")
    before = w.episode("r1")
    for m in marks:
        w.thumb("r1", "negative") if m == "thumb" else w.correct()
        assert w.episode("r1")[0] is False
    w.thumb("r1", "positive")
    assert w.episode("r1") == before


def test_an_episode_that_had_failed_stays_failed(w):
    """Fails where 👎 then 👍 turned a run that had really failed into a success to copy."""
    w.turn("r1", success=False)
    before = w.episode("r1")
    w.thumb("r1", "negative")
    w.thumb("r1", "positive")
    assert w.episode("r1") == before and before[0] is False


@pytest.mark.parametrize("refuted_first", [True, False])
def test_the_late_checks_verdict_stays(w, refuted_first):
    """Fails where a 👍 also wiped "refuted after the reply", which no thumb had set."""
    w.turn("r1")
    steps = [lambda: w.agent._relabel_episode("r1", E.REFUTED_NOTE), lambda: w.thumb("r1", "negative")]
    for s in steps if refuted_first else reversed(steps):
        s()
    w.thumb("r1", "positive")
    ok, outcome = w.episode("r1")
    assert ok is False and outcome == f"[{E.REFUTED_NOTE}] wrote kos.csv"


def test_a_thumb_up_alone_changes_nothing(w):
    """Fails where any 👍 made a success of an episode nobody had marked."""
    w.turn("r1", success=False)
    before = w.episode("r1")
    w.thumb("r1", "positive")
    assert w.episode("r1") == before


def test_only_the_answer_that_got_the_thumb(w):
    """Fails where a 👍 on one answer cleared the mark of another answer to the same words."""
    w.turn("r1")
    w.turn("r2")
    w.thumb("r2", "negative")
    w.em.undo_owner_mark("r-without-an-episode", trigger=ASK)
    w.thumb("r1", "positive")
    assert w.episode("r2")[0] is False
