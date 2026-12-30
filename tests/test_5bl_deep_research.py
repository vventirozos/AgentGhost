"""§5BL: deep research, end to end — nothing a source said is lost, nothing thin reads as complete."""
import asyncio
import time
import types

import pytest

from ghost_agent.core import project_research as pr
from ghost_agent.tools import search as S


# ── facts that differ only in a figure ───────────────────────────────────────

@pytest.mark.parametrize("facts", [
    "- 2021: Elena Markou won\n- 2022: Elena Markou won",
    "2.4 million visitors to Kos\n3.1 million visitors to Kos",
    "- 5% growth\n- 7% growth",
    "10:00 ferry\n12:00 ferry\n18:00 ferry",
    "1. 128 GB\n2. 256 GB\n3. 512 GB",
    "- -40 °C limit\n- 40 °C limit",
    "1. Elena\n2. Kosmas\n3. Elena",
])
def test_facts_that_differ_in_a_figure_are_all_kept(facts):
    """Fails where the repeat check compares facts without their leading figures: a list of winners by year kept
    its first line only."""
    assert S.tidy_extract(facts) == facts


@pytest.mark.parametrize("facts", [
    "Model A:\n- 89 euro\nModel B:\n- 89 euro",
    "**Model A**\n- 89 euro\n**Model B**\n- 89 euro",
    "- Model A\n  - 89 euro\n- Model B\n  - 89 euro",
    "## Kos\n2 ferries\n## Leros\n2 ferries",
])
def test_the_same_words_under_another_heading_are_another_fact(facts):
    """Fails where a repeat is judged without the heading it stands under: model B had no price."""
    assert S.tidy_extract(facts) == facts


def test_a_real_repeat_is_still_dropped():
    """Fails where a looping extractor's repeated block is kept, or a bullet mark makes a repeat look new."""
    assert S.tidy_extract("- a b\n* A  b.\nNONE") == "- a b"
    assert S.tidy_extract("Kos:\n- x\nKos:\n- x\nLeros:\n- x") == "Kos:\n- x\nLeros:\n- x"


def test_a_topic_keeps_its_own_figure():
    """Fails where a proposed topic loses the digits it starts with ("3D printing" → "D printing")."""
    assert pr._clean_topic_lines("1. 2026 ferry prices\n- 3D printing costs\n## 5 best ports\n2) *Kos*", 5) == [
        "2026 ferry prices", "3D printing costs", "5 best ports", "Kos*"]
