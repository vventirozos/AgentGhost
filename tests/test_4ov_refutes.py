"""§4OV (2026-10-14, operator "proceed"): verifier refutes on real traffic:
the checked text drops the away-digest; a late refute books the turn failed,
a late confirm books it passed, a weak refute books nothing."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core.reply_smoothing import strip_system_notes


# ── the judged text is the model's ──────────────────────────────────────

DIGEST = ("**Background activity while you were away:**\n  - [self-play] Candidate rule 4 — replays "
          "confirmed the fix\n\n---\n\n")


def test_the_away_digest_is_not_the_models_claim():
    assert strip_system_notes(DIGEST + "**Rule 1 (adopted):** be brief.") == "**Rule 1 (adopted):** be brief."
    two = DIGEST + "**While you were away** - project X advanced\n\n---\n\nThe answer."
    assert strip_system_notes(two) == "The answer."


def test_a_correction_banner_after_the_digest_goes_too():
    banner = "⚠️ **Correction to my previous answer:** it was 5.\n\n---\n\n"
    assert strip_system_notes(DIGEST + banner + "Body.") == "Body."


def test_a_reply_that_opens_with_its_own_short_section_is_kept():
    reply = "Here is the cascade:\n\n---\n\n**Layer 0** thinking"
    assert strip_system_notes(reply) == reply


# ── what a late verdict does to the record ──────────────────────────────

@pytest.fixture
def late_agent():
    from ghost_agent.core.agent import GhostAgent
    ag = GhostAgent.__new__(GhostAgent)
    ag.context = SimpleNamespace(verifier=None, trajectory_collector=None)
    ag._human_label_locked = lambda tid: False
    ag._backfill_trajectory_outcome = MagicMock()
    ag._emit_late_outcome_correction = MagicMock()
    ag._relabel_episode = MagicMock()
    return ag


def _refute(override="web-exec"):
    from ghost_agent.core.verifier import VerifyResult, VerifyVerdict
    r = VerifyResult(verdict=VerifyVerdict.REFUTED, confidence=0.95, reasoning="r",
                     issues=["the page throws"])
    r.override = override
    return r


def test_a_refute_books_the_turn_failed(late_agent, monkeypatch):
    monkeypatch.setattr(A, "pretty_log", lambda *a, **k: None)
    late_agent._record_late_verdict(_refute("web-exec"), "tid-2")
    late_agent._backfill_trajectory_outcome.assert_called_once()
    assert late_agent._backfill_trajectory_outcome.call_args.args[:2] == ("tid-2", "failed")


def test_a_confirm_is_untouched(late_agent, monkeypatch):
    from ghost_agent.core.verifier import VerifyResult, VerifyVerdict
    monkeypatch.setattr(A, "pretty_log", lambda *a, **k: None)
    late_agent._record_late_verdict(VerifyResult(verdict=VerifyVerdict.CONFIRMED, confidence=0.9,
                                                 reasoning="ok", issues=[]), "tid-4")
    assert late_agent._backfill_trajectory_outcome.call_args.args[:2] == ("tid-4", "passed")


def test_a_low_confidence_refute_is_not_recorded_as_a_failure(late_agent, monkeypatch):
    monkeypatch.setattr(A, "pretty_log", lambda *a, **k: None)
    r = _refute()
    r.confidence = 0.5
    late_agent._record_late_verdict(r, "tid-5")
    late_agent._backfill_trajectory_outcome.assert_not_called()


def test_r1_a_model_heading_is_not_a_digest():
    reply = "**While you were away** I fixed three bugs: " + "details " * 300 + "\n\n---\n\nThe rest"
    assert strip_system_notes(reply) == reply
