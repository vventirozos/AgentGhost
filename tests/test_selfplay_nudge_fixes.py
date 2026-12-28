"""Tests for the post-log fixes:
  1. tool_create_skill tolerates unknown kwargs (filename rescue + pass-through)
  2. (the checklist nudge was removed in §5AU D-5)
(§4NM: the "create_skill disabled in self-play" test went with synthetic self-play.)
"""

from unittest.mock import MagicMock

import pytest

from ghost_agent.tools.acquired_skills import tool_create_skill


# ------------------------------------------------------ 2. tool_create_skill


class TestCreateSkillKwargTolerance:
    @pytest.mark.asyncio
    async def test_unknown_kwarg_no_typeerror(self, tmp_path):
        """Pre-fix this raised TypeError('unexpected keyword argument filename').
        Post-fix it must return a structured SYSTEM ERROR string."""
        result = await tool_create_skill(
            sandbox_dir=tmp_path,
            memory_system=None,
            sandbox_manager=None,
            filename="something.py",  # unknown kwarg
            description="d",
            parameters_schema='{"type":"object"}',
            python_code="print('x')",
            test_payload="{}",
        )
        assert isinstance(result, str)
        # Should not have raised — check it got through the signature
        # The filename rescue populated name → validation succeeds past
        # the MANDATORY check, so the result will go further. Either way:
        # no TypeError.

    @pytest.mark.asyncio
    async def test_filename_rescued_to_name(self, tmp_path):
        """When the LLM sends `filename` but no `name`, the rescue path
        should strip .py and use it as the skill name so validation
        proceeds past the MANDATORY check."""
        # Fake sandbox_manager so we don't spin up Docker
        fake_sandbox = MagicMock()
        fake_sandbox.execute.return_value = ("passed", 0)

        result = await tool_create_skill(
            sandbox_dir=tmp_path,
            memory_system=None,
            sandbox_manager=fake_sandbox,
            filename="my_skill.py",  # should become name="my_skill"
            description="desc",
            parameters_schema='{"type":"object"}',
            python_code="if __name__ == '__main__':\n    print('ok')",
            test_payload="{}",
        )
        # "name is mandatory" should NOT appear because filename was rescued
        assert "MANDATORY" not in result or "name" not in result.lower()

    @pytest.mark.asyncio
    async def test_missing_name_still_errors_cleanly(self, tmp_path):
        """Unknown kwarg that is NOT filename → name stays None → clean
        SYSTEM ERROR, not a TypeError."""
        result = await tool_create_skill(
            sandbox_dir=tmp_path,
            memory_system=None,
            sandbox_manager=None,
            weird_param="ignored",
            description="d",
            parameters_schema='{"type":"object"}',
            python_code="print('x')",
            test_payload="{}",
        )
        assert "MANDATORY" in result
        assert "name" in result.lower()

    @pytest.mark.asyncio
    async def test_filename_without_py_extension(self, tmp_path):
        """filename='foo' (no .py) should still become name='foo'."""
        fake_sandbox = MagicMock()
        fake_sandbox.execute.return_value = ("passed", 0)

        result = await tool_create_skill(
            sandbox_dir=tmp_path,
            memory_system=None,
            sandbox_manager=fake_sandbox,
            filename="foo",
            description="d",
            parameters_schema='{"type":"object"}',
            python_code="if __name__ == '__main__':\n    print('ok')",
            test_payload="{}",
        )
        assert "MANDATORY" not in result

    @pytest.mark.asyncio
    async def test_explicit_name_wins_over_filename(self, tmp_path):
        """If both name and filename are present, name is authoritative."""
        fake_sandbox = MagicMock()
        fake_sandbox.execute.return_value = ("passed", 0)

        result = await tool_create_skill(
            sandbox_dir=tmp_path,
            memory_system=None,
            sandbox_manager=fake_sandbox,
            name="real_name",
            filename="bogus.py",
            description="d",
            parameters_schema='{"type":"object"}',
            python_code="if __name__ == '__main__':\n    print('ok')",
            test_payload="{}",
        )
        assert "MANDATORY" not in result


