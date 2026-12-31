"""§4SZ: a thumbs-down is answered, once, with how to state a rule.

The label alone no longer feeds anything that changes the agent (the replay loop it
seeded is removed); the one thing that does is a rule the owner states."""
import json
from pathlib import Path

import pytest

from ghost_agent.core import owner_rules as R
from tests.helpers import eval_js
from tests import test_human_feedback as HF      # (the class by name would be collected here again)


# ── the server says it ──────────────────────────────────────────────────────

def _post(tmp_path, *signals):
    ep = HF.TestFeedbackEndpoint()
    c_ = HF._collector(tmp_path)
    HF._write_traj(c_, "r9")
    with ep._client(ep._make_app(c_)) as c:
        return [c.post("/api/feedback", headers=ep.HDRS, json={"request_id": "r9", "signal": s}).json()
                for s in signals]


def test_a_thumbs_down_carries_the_hint_and_a_thumbs_up_does_not(tmp_path):
    down, up = _post(tmp_path, "negative", "positive")
    assert down["ok"] is True and down["hint"] == R.FEEDBACK_HINT
    assert up["ok"] is True and "hint" not in up


def test_the_same_thumbs_down_again_is_not_answered_again(tmp_path):
    first, again = _post(tmp_path, "negative", "negative")
    assert first["hint"] == R.FEEDBACK_HINT
    assert again.get("unchanged") is True and "hint" not in again


def test_a_label_that_was_not_recorded_carries_no_hint(tmp_path):
    ep = HF.TestFeedbackEndpoint()
    with ep._client(ep._make_app(HF._collector(tmp_path))) as c:
        r = c.post("/api/feedback", headers=ep.HDRS, json={"request_id": "nobody", "signal": "negative"})
    assert r.status_code == 404 and "hint" not in r.json()


# ── the web client shows it once per page ───────────────────────────────────

# The page's own `sendFeedback` is loaded and RUN by node (which reads app.js itself): the code from
# the hint's page flag up to the next top-level function, given stubs for the page around it.


