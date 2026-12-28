"""Tests for the Reflective Self-Evaluation (Verifier) module."""

import pytest
from unittest.mock import AsyncMock, MagicMock
import json

from ghost_agent.core.verifier import Verifier, VerifyResult, VerifyVerdict


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.chat_completion = AsyncMock()
    client.route = AsyncMock(return_value=None)  # Force fallback to direct call
    return client


@pytest.fixture
def verifier(mock_llm_client):
    return Verifier(llm_client=mock_llm_client)


class TestVerifyResult:
    def test_confirmed_passes(self):
        r = VerifyResult(verdict=VerifyVerdict.CONFIRMED, confidence=0.9)
        assert r.passed() is True

    def test_refuted_fails(self):
        r = VerifyResult(verdict=VerifyVerdict.REFUTED, confidence=0.8)
        assert r.passed() is False

    def test_uncertain_fails(self):
        r = VerifyResult(verdict=VerifyVerdict.UNCERTAIN, confidence=0.5)
        assert r.passed() is False

    def test_to_dict(self):
        r = VerifyResult(
            verdict=VerifyVerdict.CONFIRMED,
            confidence=0.95,
            reasoning="All good",
            issues=["minor: formatting"],
        )
        d = r.to_dict()
        assert d["verdict"] == "CONFIRMED"
        assert d["confidence"] == 0.95
        assert d["issues"] == ["minor: formatting"]


class TestVerifier:
    async def test_the_answer_comes_back_parsed(self, verifier, mock_llm_client):
        mock_llm_client.chat_completion.return_value = {
            "choices": [{"message": {"content": json.dumps({"correct": True, "why": "the user says so"})}}]}
        assert await verifier._call_llm("is it so?", json_only=True) == {"correct": True, "why": "the user says so"}

    async def test_no_llm_malformed_json_and_an_exception_are_no_answer(self, verifier, mock_llm_client):
        assert await Verifier(llm_client=None)._call_llm("is it so?") == {}
        mock_llm_client.chat_completion.return_value = {
            "choices": [{"message": {"content": "Not valid JSON at all"}}]}
        assert await verifier._call_llm("is it so?") == {}
        mock_llm_client.chat_completion.side_effect = Exception("LLM down")
        assert await verifier._call_llm("is it so?") == {}

    def test_a_model_verdict_becomes_a_result(self, verifier):
        r = verifier._build_verify_result({"verdict": "REFUTED", "confidence": 0.85, "reasoning": "no",
                                           "issues": ["Incorrect calculation"]})
        assert r.verdict == VerifyVerdict.REFUTED and r.confidence == 0.85 and not r.passed()
        assert r.issues == ["Incorrect calculation"]

    def test_nan_and_infinity_confidence_never_mint_certainty(self, verifier):
        """min(1.0, nan) is 1.0, so `"confidence": NaN` (json.loads accepts
        it) minted a FULL-confidence verdict. NaN/±Inf mean "none stated"."""
        for raw in ('{"verdict":"REFUTED","confidence": NaN}',
                    '{"verdict":"CONFIRMED","confidence": Infinity}',
                    '{"verdict":"REFUTED","confidence": -Infinity}'):
            assert verifier._build_verify_result(json.loads(raw)).confidence == pytest.approx(0.5), raw

    def test_issues_string_is_coerced_to_a_list(self, verifier):
        """`"issues": "text"` was iterated as CHARACTERS (logs: 'n; o; t')."""
        r = verifier._build_verify_result({"verdict": "REFUTED", "confidence": 0.9, "issues": "the figure is wrong"})
        assert r.issues == ["the figure is wrong"]
        r2 = verifier._build_verify_result({"verdict": "REFUTED", "confidence": 0.9, "issues": ["a", "", None, "b"]})
        assert r2.issues == ["a", "b"]

    def test_parse_json_extracts_from_text(self):
        text = 'Some preamble\n{"verdict": "CONFIRMED", "confidence": 0.8}\nsome trailing'
        result = Verifier._parse_json(text)
        assert result["verdict"] == "CONFIRMED"

    def test_parse_json_empty(self):
        assert Verifier._parse_json("") == {}
        assert Verifier._parse_json(None) == {}

    def test_parse_json_never_returns_non_dict(self):
        # A judge replying with a bare array/string used to escape as-is;
        # callers do `.get(...)` on the result, so that AttributeError'd
        # in the caller.
        assert Verifier._parse_json("[1, 2, 3]") == {}
        assert Verifier._parse_json('"just a string"') == {}
        assert Verifier._parse_json(json.dumps(["a", "b"])) == {}
        # Array of dicts: the fragment walk may salvage one, but the
        # return value must still be a dict.
        assert isinstance(
            Verifier._parse_json('[{"a": 1}, {"b": 2}]'), dict)

    def test_parse_json_salvages_singleton_dict_array(self):
        wrapped = json.dumps([{"verdict": "CONFIRMED", "confidence": 0.8}])
        assert Verifier._parse_json(wrapped) == {
            "verdict": "CONFIRMED", "confidence": 0.8}

    def test_build_verify_result_requires_verdict_key(self, verifier):
        # A parseable dict with no "verdict" key (typically an inner
        # fragment of a truncated reply) is not a verdict — it must read
        # as "skipped" (None), not fabricate UNCERTAIN@0.5.
        assert verifier._build_verify_result(
            {"suspect": 2, "real": True}) is None
        # Key present but null still degrades to UNCERTAIN (unchanged).
        res = verifier._build_verify_result({"verdict": None})
        assert res is not None
        assert res.verdict == VerifyVerdict.UNCERTAIN


@pytest.mark.parametrize("reply, want", [
    # World where it fails: a cut-off thinking block's own braces are read as the answer.
    ('<think>maybe {"verdict": "REFUTED", "confidence": 0.9}', None),
    # World where it fails: a note after the verdict replaces it.
    ('{"verdict": "REFUTED", "confidence": 0.8}\nNote: {"verdict": "CONFIRMED"}', "REFUTED"),
    # World where it fails: a draft before the final answer wins over it.
    ('{"verdict": "CONFIRMED", "confidence": 0.6}\nFinal:\n{"verdict": "REFUTED", "confidence": 0.9}', "REFUTED"),
    # World where it fails: an answer with an object inside it, after a line of prose, is lost.
    ('Here it is: {"verdict": "REFUTED", "confidence": 0.9, "seen": {"a": {"b": 1}, "c": 2}}', "REFUTED"),
])
def test_the_verdict_is_read_out_of_an_untidy_reply(reply, want):
    v = Verifier(llm_client=None)
    got = v._build_verify_result(v._parse_json(reply))
    assert (got.verdict.value if got else None) == want


def test_a_placeholder_is_not_an_issue():
    """World where it fails: the repair round is told to fix "None"."""
    v = Verifier(llm_client=None)
    got = v._build_verify_result({"verdict": "REFUTED", "confidence": 0.9,
                                  "issues": ["None", "N/A", "No problems found.", "the sky is green"]})
    assert got.issues == ["the sky is green"]


@pytest.mark.parametrize("word, want", [
    ("REFUTED.", "REFUTED"), (" confirmed ", "CONFIRMED"), ("REFUTE", "REFUTED"),
    ("CONFIRMED (partially)", "CONFIRMED"), ("perhaps", "UNCERTAIN")])
def test_the_verdict_word_is_read_in_the_forms_models_write(word, want):
    """World where it fails: a full stop after REFUTED turns the refusal into "undecided"."""
    got = Verifier(llm_client=None)._build_verify_result({"verdict": word, "confidence": 0.9})
    assert got.verdict.value == want
