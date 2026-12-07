"""§4WP — today's owner-fact word rule held to the scorecard (scripts/recall_scorecard.py).

Pins the CURRENT results both ways: every passing check must keep passing, and every
known failure is listed — a change that fixes one must move it out of KNOWN_FAIL,
a change that breaks a passing check fails here. §4WP measured two replacements of
the 5-letter prefix rule; both lost real owner answers, so the rule stays (B1 on live
recalls: 8 of 77 calls got one unrelated owner line).
Fictional owner data only (Elena, Markos, Kosmas, Petros, Bruno)."""
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "recall_scorecard", Path(__file__).resolve().parents[1] / "scripts" / "recall_scorecard.py")
scorecard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scorecard)

#: checks that fail with today's rule (B1's general queries among them) — stated limits
KNOWN_FAIL = {
    'owner: when was I born?',
    'owner: what tools do I use?',
    'general: compare python and go',
    'general: relational database normalization',
    'general: my notes on relational database normalization',
    'general: locate a file in linux',
    'general: what was the X investigation about',
    'general: interactive charts in d3',
    'general: compact a sqlite database',
    'general: medical imaging dataset formats',
    'general: related posts plugin for wordpress',
    'general: installation guide for postgres',
    'general: conditional formatting in excel',
    'general: visitor counter for a website',
    'general: investigate a memory leak',
    'general: companion planting for tomatoes',
    'general: relative paths in python',
    'general: medicare coverage rules',
    'general: preferable ways to cache in redis',
    'general: interaction design patterns',
    'general: an investor pitch deck outline',
    'general: where is the eiffel tower located',
    'general: professional email template',
    'general: seasonal allergies remedies',
    'general: marriage certificate translation',
    'general: asset allocation for a beginner',
    'general: linux birthday party ideas',
    'general: python family of languages',
    'hydration: my allergies',
    'hydration: allergies',
    'hydration: medications',
    'hydration: my medicines',
    'hydration: my marriage',
    'topic: running a marathon | (User) -[RUNS]-> (5k on sundays)',
    'topic: interactive maps | (User) -[HAS_INTEREST]-> (astronomy)',
    'topic: compact cars | (User) -[HAS_COMPANY]-> (orbitdata)',
    'topic: memorable quotes | (User) -[HAS_PREFERENCES_MEMORY_USAGE_NOTE]-> (keep it short)',
    'topic: investigation report template | (User) -[INVESTED_IN]-> (world fund)',
    'covers: companion ~ company',
    'pair: my car? ~ HAS_CARS',
    'pair: my compare? ~ HAS_COMPANY',
    'pair: my investigation? ~ HAS_INVESTMENTS',
    'pair: my relational? ~ HAS_RELATIONSHIPS',
    'pair: my companion? ~ HAS_COMPANY',
    'pair: my located? ~ HAS_LOCATION',
    'pair: my locate? ~ HAS_LOCATION',
    'NEW owner: what is my hobby?',
    'NEW owner: where am I living?',
    'NEW owner: what do I drive?',
    'NEW owner: where did I study?',
    'NEW owner: where am I based?',
}

_RESULTS = scorecard.run()


@pytest.mark.parametrize("check", sorted(_RESULTS))
def test_scorecard(check):
    if check in KNOWN_FAIL:
        assert not _RESULTS[check], f"{check} now passes — move it out of KNOWN_FAIL"
    else:
        assert _RESULTS[check], check


def test_the_scorecard_is_not_trimmed():
    """The bar only grows."""
    assert len(_RESULTS) >= 186
