"""§5AN: Splash 1.9.2 changed ``timings.prompt_n`` from the whole prompt to the
tokens it read (cache left out, as llama-server counts). The agent must count
the same read tokens, and the same whole prompt, from a 1.9.1 reply and from a
1.9.2 reply, because a rollback is 1.9.1. The reply shapes are the ones the
live servers returned on 2026-12-27.
"""
import pytest

from ghost_agent.core import engine as E
from ghost_agent.core.node_throughput import NodeThroughput, MIN_PREFILL_SAMPLE_TOKENS


def _reply(version, whole, cached, ms=1000.0, usage=True, prefill=True):
    read = whole - cached
    r = {"timings": {"prompt_n": whole if version == "1.9.1" else read, "cache_n": cached,
                     "prompt_ms": ms, "predicted_n": 2, "predicted_ms": 50.0},
         "metrics": {"cache": {"matched_tokens": cached}}}
    if prefill:
        r["metrics"]["prefill"] = {"tokens": read}
    if usage:
        r["usage"] = {"prompt_tokens": whole, "completion_tokens": 2,
                      "prompt_tokens_details": {"cached_tokens": cached}}
    return r


@pytest.mark.parametrize("version", ["1.9.1", "1.9.2"])
@pytest.mark.parametrize("whole,cached", [(178, 128), (161, 32), (32000, 30000), (5000, 0), (900, 900), (3, 1)])
def test_read_and_whole_are_the_same_from_both_versions(version, whole, cached):
    r = _reply(version, whole, cached)
    assert E.prompt_read(r) == whole - cached
    assert E.prompt_whole(r) == whole


def test_a_192_reply_is_not_cut_by_its_cache_a_second_time():
    # 6,000 read beside 4,000 cached: the old rule gave 2,000
    r = _reply("1.9.2", 10000, 4000)
    assert r["timings"]["prompt_n"] == 6000
    assert E.prompt_read(r) == 6000
    # more cached than read: the old rule gave 0
    assert E.prompt_read(_reply("1.9.2", 31000, 30000)) == 1000


def test_a_191_reply_still_loses_its_cache():
    r = _reply("1.9.1", 10000, 4000)
    assert r["timings"]["prompt_n"] == 10000
    assert E.prompt_read(r) == 6000


def test_without_the_whole_count_the_read_part_is_splashs_own_prefill_count():
    # metrics.prefill.tokens is the read count in both versions
    for v in ("1.9.1", "1.9.2"):
        r = _reply(v, 10000, 4000, usage=False)
        assert E.prompt_read(r) == 6000
        assert E.prompt_whole(r) == 10000


@pytest.mark.parametrize("version", ["1.9.1", "1.9.2"])
@pytest.mark.parametrize("prefill", ["absent", None, "x", True, float("nan"), -1, "not a dict"])
def test_a_cache_and_nothing_that_tells_the_version_teaches_nothing(version, prefill):
    r = _reply(version, 10000, 4000, usage=False, prefill=False)
    if prefill == "not a dict":
        r["metrics"]["prefill"] = "no"
    elif prefill != "absent":
        r["metrics"]["prefill"] = {"tokens": prefill}
    assert E.prompt_read(r) is None         # 1.9.1 would be 6,000 of 10,000; 1.9.2 6,000 of 6,000
    assert E.prompt_whole(r) is None
    nt = NodeThroughput()
    nt.observe("http://n", r)
    assert (nt._rates.get("http://n") or [None])[0] is None


@pytest.mark.parametrize("version", ["1.9.1", "1.9.2"])
def test_with_no_cache_the_two_versions_agree_and_prompt_n_is_enough(version):
    r = _reply(version, 5000, 0, usage=False, prefill=False)
    assert E.prompt_read(r) == 5000 and E.prompt_whole(r) == 5000


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": None}, {"prompt_tokens": 0}, {"prompt_tokens": True},
                                   {"prompt_tokens": "178"}, {"prompt_tokens": float("nan")}, "x"])
def test_a_usage_block_that_counts_nothing_is_no_whole_count(usage):
    r = _reply("1.9.2", 10000, 4000, usage=False)
    r["usage"] = usage
    assert E.prompt_read(r) == 6000         # from the prefill count
    assert E.prompt_whole(r) == 10000       # prefill + cache, not the 6,000 of prompt_n


def test_a_cache_count_that_is_no_count_takes_nothing_off():
    for c in (None, "128", True, float("nan"), float("inf"), -5):
        r = _reply("1.9.1", 10000, 4000)
        r["timings"]["cache_n"] = c
        assert E.prompt_read(r) == 10000


def test_a_llama_reply_is_counted_as_before():
    llama = {"timings": {"prompt_n": 29, "cache_n": 128, "prompt_ms": 50},
             "usage": {"prompt_tokens": 157}}
    assert E.prompt_read(llama) == 29
    assert E.prompt_whole(llama) == 29      # unchanged: llama's density reads prompt_n
    assert E.prompt_whole({"timings": {"prompt_n": 4900}}) == 4900
    for bad in (None, {}, {"timings": None}, {"timings": {"prompt_n": "9"}}, {"timings": {"prompt_n": True}},
                {"timings": {"prompt_n": float("inf")}}, {"metrics": {}, "timings": {}}):
        assert E.prompt_whole(bad) is None


def test_whole_comes_from_usage_even_when_timings_are_missing():
    assert E.prompt_whole({"metrics": {}, "usage": {"prompt_tokens": 178}}) == 178


@pytest.mark.parametrize("version", ["1.9.1", "1.9.2"])
def test_the_reading_speed_learned_is_the_same_from_both_versions(version):
    nt = NodeThroughput()
    # 30,000 cached, 2,000 read in 2 s: 1,000 tokens a second
    assert nt.observe("http://n", _reply(version, 32000, 30000, ms=2000.0))
    rate = nt._rates["http://n"][0]
    assert 990 <= rate <= 1010


@pytest.mark.parametrize("version", ["1.9.1", "1.9.2"])
def test_density_divides_by_the_whole_prompt_from_both_versions(version):
    from ghost_agent.core.llm import LLMClient
    llm = LLMClient.__new__(LLMClient)
    llm.node_throughput = NodeThroughput()
    whole = max(4000, MIN_PREFILL_SAMPLE_TOKENS * 4)
    # three quarters of the prompt came from the cache
    assert llm.note_distill_density(whole * 4, _reply(version, whole, whole * 3 // 4)) is True
    assert llm.node_throughput._density == pytest.approx(4.0)


# --- the two servers' own replies to the same second turn, captured 2026-12-27 ---

_LIVE_191 = {"usage": {"prompt_tokens": 178, "completion_tokens": 2, "total_tokens": 180,
                       "prompt_tokens_details": {"cached_tokens": 128, "prefix_tokens": 160, "state_source": "memory"}},
             "timings": {"prompt_n": 178, "prompt_ms": 86.828, "predicted_n": 2, "predicted_ms": 50.267, "cache_n": 128},
             "metrics": {"prefill": {"tokens": 50}, "cache": {"status": "hit", "matched_tokens": 128}}}
_LIVE_192 = {"usage": {"prompt_tokens": 178, "completion_tokens": 2, "total_tokens": 180,
                       "prompt_tokens_details": {"cached_tokens": 128, "prefix_tokens": 160, "state_source": "memory"}},
             "timings": {"prompt_n": 50, "prompt_ms": 86.891, "predicted_n": 2, "predicted_ms": 50.426, "cache_n": 128},
             "metrics": {"prefill": {"tokens": 50}, "cache": {"status": "hit", "matched_tokens": 128}}}
_LIVE_192_MISS = {"usage": {"prompt_tokens": 161, "prompt_tokens_details": {"cached_tokens": 0}},
                  "timings": {"prompt_n": 161, "prompt_ms": 231.677, "cache_n": 0},
                  "metrics": {"prefill": {"tokens": 161}, "cache": {"status": "miss", "matched_tokens": 0}}}


def test_the_captured_replies_of_both_servers_count_the_same():
    for r in (_LIVE_191, _LIVE_192):
        assert E.prompt_read(r) == 50 and E.prompt_whole(r) == 178
    assert E.prompt_read(_LIVE_192_MISS) == 161 and E.prompt_whole(_LIVE_192_MISS) == 161
