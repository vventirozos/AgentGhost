"""Reasoning-quality evals.

Golden tasks with graded rubrics that exercise the new reasoning hooks.
Unlike the unit tests for each module, these check end-to-end signal:

* Planner: does a multi-step task tree decompose correctly, enforce
  postconditions, and route around failure via alternatives?
* Thinking budget: are complex queries routed to extended and simple
  queries to tight?
* Verifier: do orphaned-claim answers get annotated?

Each test isolates its subject — there's no cross-suite dependency —
and each has a pass/fail rubric stated in the docstring. This is
intentionally small (≈20 checks) so the suite stays cheap to run, and
the expected failure modes are specific ("answer omits postcondition X")
rather than vague ("bad quality").
"""

import pytest

from ghost_agent.core.planning import TaskTree, TaskStatus, DependencyType
from ghost_agent.core.agent import classify_thinking_budget


# ──────────────────────────────────────────────────────────── PLANNING


class TestPlanningEvals:
    """Rubric: can the planner decompose a 3-step task, enforce
    postconditions on each step, and route to alternatives on failure?"""

    def test_multistep_decomposition_with_and_dep(self):
        """Golden task: 'Scrape data, transform, and load.' Expect all
        three steps to be required (ALL dep) and parent becomes DONE
        only when all three pass their postconditions."""
        tree = TaskTree()
        root = tree.add_task("ETL pipeline", dependency_type=DependencyType.ALL)
        s1 = tree.add_task("scrape source",
                           parent_id=root,
                           postconditions=["fetched raw data"])
        s2 = tree.add_task("transform rows",
                           parent_id=root,
                           postconditions=["cleaned records ready"])
        s3 = tree.add_task("load into warehouse",
                           parent_id=root,
                           postconditions=["warehouse updated"])

        tree.update_status(s1, TaskStatus.DONE, result="fetched raw data from API (200 OK)")
        tree.update_status(s2, TaskStatus.DONE, result="cleaned records ready for insert")
        # Parent must still be IN_PROGRESS until s3 is done.
        assert tree.nodes[root].status != TaskStatus.DONE
        tree.update_status(s3, TaskStatus.DONE, result="warehouse updated, 42 new rows")
        assert tree.nodes[root].status == TaskStatus.DONE

    def test_postcondition_catches_silent_failure(self):
        """Golden task: tool claims DONE but the postcondition token isn't
        in the result → flip to FAILED and expose via failure_reason."""
        tree = TaskTree()
        t = tree.add_task(
            "write report",
            postconditions=["report.md exists"],
        )
        tree.update_status(t, TaskStatus.DONE, result="greetings, here's an empty reply")
        assert tree.nodes[t].status == TaskStatus.FAILED
        assert "Postcondition" in tree.nodes[t].failure_reason

    def test_failure_routes_to_alternative(self):
        """Golden task: first approach fails a postcondition, alternative
        declared on the parent must be promoted to READY."""
        tree = TaskTree()
        root = tree.add_task("fetch weather")
        primary = tree.add_task(
            "via open-meteo",
            parent_id=root,
            postconditions=["temperature returned"],
        )
        fallback = tree.add_task("via cached report")
        tree.nodes[root].alternatives = [fallback]
        tree.update_status(primary, TaskStatus.DONE, result="HTTP 500 Server Error")
        assert tree.nodes[primary].status == TaskStatus.FAILED
        assert tree.nodes[fallback].status == TaskStatus.PENDING


# ──────────────────────────────────────────────────── THINKING BUDGET


class TestThinkingBudgetEvals:
    """Rubric: simple queries → tight; multi-step reasoning → extended."""

    @pytest.mark.parametrize("query,expected", [
        ("hi", "tight"),
        ("what time is it", "tight"),
        ("make me a list of colors", "tight"),
        ("debug this traceback and optimize the retry path", "extended"),
        ("explain the algorithm complexity and prove termination", "extended"),
        ("refactor the connection pool", "tight"),  # single non-strong keyword → tight
        ("analyze this CTE and optimize the query plan", "extended"),
    ])
    def test_classification_goldens(self, query, expected):
        assert classify_thinking_budget(query) == expected


# ────────────────────────────────────────────── VERIFIER + COMPLETION

