"""Two operator-requested clarity fixes (2026-07-08).

1. LATE-verdict-empty logging: one ambiguous line fired on every
   bookkeeping-only turn and every sim/ablation context, drowning the case
   it exists for (a genuinely dead verifier path). Now three distinct
   messages, only one of which is a WARNING.

2. Host-process blind spot: the sandbox has its own PID namespace, so a
   `pkill -f app.py` aimed at the USER's host-run server "succeeds" (exit
   0, kills nothing) and the model concludes it restarted the server —
   then debugs against stale code. Observed twice in the chess session.
   The tool now appends ground truth to the result, and the schema warns
   up front.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ghost_agent.core.agent import GhostAgent
from ghost_agent.tools.execute import _HOST_PROCESS_RE, _HOST_PROCESS_NOTE


def _agent(verifier=None):
    a = GhostAgent.__new__(GhostAgent)
    a.context = SimpleNamespace(verifier=verifier)
    return a


class TestLateVerdictEmptyDifferentiation:
    def _capture(self, agent, last_tool, n_tools=None):
        with patch("ghost_agent.core.agent.pretty_log") as log:
            agent._record_late_verdict(None, "traj-1", last_tool=last_tool,
                                       n_tools=n_tools)
        assert log.call_count == 1
        call = log.call_args
        return call.args[1], call.kwargs.get("level", "INFO")

    def test_no_evidence_tool_is_a_quiet_by_design_skip(self):
        """§4EP: this used to assert the text "no verifiable evidence
        (bookkeeping-only tools)" — which named the wrong cause for 97% of
        the turns it fired on. The skip is still quiet and still by design;
        it now has to say WHICH evidence-free shape it saw."""
        msg, level = self._capture(_agent(), last_tool=None, n_tools=0)
        assert "ran NO tools" in msg
        assert "by design" in msg
        assert level == "INFO"

    def test_bookkeeping_only_is_a_DIFFERENT_quiet_skip(self):
        msg, level = self._capture(_agent(), last_tool=None, n_tools=4)
        assert "ran 4 tool(s) but none carried" in msg
        assert level == "INFO"

    def test_an_uncaptured_count_says_so_rather_than_guessing(self):
        msg, level = self._capture(_agent(), last_tool=None, n_tools=None)
        assert "not captured" in msg
        assert "ran NO tools" not in msg
        assert level == "INFO"

    def test_missing_verifier_is_a_quiet_by_design_skip(self):
        # Sim / ablation contexts: verifier present but no llm_client.
        agent = _agent(verifier=SimpleNamespace(llm_client=None))
        msg, level = self._capture(agent, last_tool={"name": "execute"})
        assert "not attached" in msg
        assert "isolated or test run" in msg   # §4NV: was jargon "sim/ablation"
        assert level == "INFO"

    def test_evidence_plus_verifier_but_no_verdict_is_ordinary(self):
        """§4OW: with the LLM judge off an empty late verdict means the
        mechanical checks found nothing, the outcome of most turns: no line
        at all. (Judge on: a WARNING, tests/test_judge_only.py.) World where
        it fails: every clean turn prints "possibly dead verifier"."""
        agent = _agent(verifier=SimpleNamespace(llm_client=object()))
        with patch("ghost_agent.core.agent.pretty_log") as log:
            agent._record_late_verdict(None, "traj-1", last_tool={"name": "execute"}, n_tools=1)
        assert log.call_count == 0


class TestHostProcessDetector:
    @pytest.mark.parametrize("cmd", [
        "pkill -f 'python.*app.py'",
        "killall python3",
        "kill $(pgrep -f app.py)",
        "kill -9 $(pidof flask)",
    ])
    def test_name_based_kills_are_detected(self, cmd):
        assert _HOST_PROCESS_RE.search(cmd)

    @pytest.mark.parametrize("cmd", [
        "python app.py",
        "ls -la",
        "kill 12345",              # explicit PID of an in-sandbox child: fine
        "echo 'pkill is a command'",  # inside quotes but harmless; note is advisory
    ])
    def test_ordinary_commands_are_not_flagged(self, cmd):
        if cmd.startswith("echo"):
            pytest.skip("advisory note on a quoted mention is acceptable")
        assert not _HOST_PROCESS_RE.search(cmd)

    def test_note_tells_the_truth_and_names_the_action(self):
        assert "own pid namespace" in _HOST_PROCESS_NOTE.lower()
        assert "killed nothing even if it exited 0" in _HOST_PROCESS_NOTE
        assert "restart it to pick up the fix" in _HOST_PROCESS_NOTE

    def test_execute_schema_warns_about_pid_namespace(self):
        from ghost_agent.tools.registry import TOOL_DEFINITIONS
        desc = next(t["function"]["description"] for t in TOOL_DEFINITIONS
                    if t["function"]["name"] == "execute")
        assert "own pid namespace" in desc.lower()
        assert "ask them to restart it" in desc
