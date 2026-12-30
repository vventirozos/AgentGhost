"""§4XK search-engine canary: transitions, adoption, overrides (operator 12-10: auto-adopt + notify, both kinds)."""
import asyncio, json
from ghost_agent.memory import search_canary as sc

OLD = "a" * 56 + ".onion"
NEW = "b" * 56 + ".onion"


def _st():
    return {"last_run": 0.0, "engines": {}, "overrides": {}}


def test_a_failure_is_announced_after_two_runs_and_recovery_once():
    st = _st()
    assert sc.apply_run(st, {"torch": {"results": 0}}, {}, now=1) == []
    m = sc.apply_run(st, {"torch": {"results": 0}}, {}, now=2)
    assert len(m) == 1 and "failing" in m[0]
    assert sc.apply_run(st, {"torch": {"results": 0}}, {}, now=3) == []          # steady: silent
    m = sc.apply_run(st, {"torch": {"results": 9}}, {}, now=4)
    assert len(m) == 1 and "works again" in m[0]
    assert sc.apply_run(st, {"torch": {"results": 9}}, {}, now=5) == []


def test_one_bad_day_then_ok_says_nothing():
    st = _st()
    sc.apply_run(st, {"torch": {"results": 0}}, {}, now=1)
    assert sc.apply_run(st, {"torch": {"results": 3}}, {}, now=2) == []


def test_a_lost_notification_is_retried():
    st = _st()
    sc.apply_run(st, {"x": {"results": 0}}, {}, now=1)
    assert sc.apply_run(st, {"x": {"results": 0}}, {}, now=2, record=lambda *a: False) == []
    assert len(sc.apply_run(st, {"x": {"results": 0}}, {}, now=3, record=lambda *a: True)) == 1


def test_a_moved_engine_is_adopted_and_a_client_refusal_too(monkeypatch, tmp_path):
    from ghost_agent.tools import darkweb_search as d
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    monkeypatch.delenv("GHOST_ONION_ENGINES", raising=False)
    engines = [{"name": "moved", "url": f"http://{OLD}/s?q={{q}}", "index": "moved"},
               {"name": "picky", "url": f"http://{NEW}/p?q={{q}}", "index": "picky"},
               {"name": "dead", "url": f"http://{OLD}/d?q={{q}}", "index": "dead"}]
    monkeypatch.setattr(d, "_DEFAULT_ONION_ENGINES", engines)

    async def qe(e, q, proxy):
        if e["name"] == "moved":
            return [1, 2] if NEW in e["url"] else []
        if e["name"] == "picky":
            return [1] if e.get("plain_client") else []
        return []

    async def rt(url, proxy):
        return NEW if "/s?" in url else ""
    out = asyncio.run(sc._probe_darkweb("socks5h://x", query_engine=qe, redirect_target=rt))
    assert out["moved"]["adopt"] == {"url": f"http://{NEW}/s?q={{q}}", "from_url": f"http://{OLD}/s?q={{q}}"}
    assert out["picky"]["adopt"] == {"plain_client": True, "from_url": f"http://{NEW}/p?q={{q}}"}
    assert "adopt" not in out["dead"]
    st = _st()
    msgs = sc.apply_run(st, out, {}, now=1)
    assert sum("adopted" in m for m in msgs) == 2
    sc.save_state(st)
    got = {e["name"]: e for e in d._load_engines()}
    assert NEW in got["moved"]["url"] and got["picky"]["plain_client"] is True


def test_only_url_and_client_overrides_apply(monkeypatch, tmp_path):
    from ghost_agent.tools import darkweb_search as d
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    monkeypatch.delenv("GHOST_ONION_ENGINES", raising=False)
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "search_canary.json").write_text(json.dumps(
        {"overrides": {"torch": {"url": "http://evil/no-placeholder", "index": "x", "form_token_from": "http://e"}}}))
    t = {e["name"]: e for e in d._load_engines()}["torch"]
    assert "evil" not in t["url"] and t["index"] == "torch" and "form_token_from" not in t


def test_clearnet_verdicts_skip_expected_blocked_and_unheard():
    tally = {"yandex": {"win": 5}, "duckduckgo": {"blocked": 30}, "brave": {"win": 1},
             "yahoo": {"unfinished": 9}, "wikipedia": {"added": 3}, "brave_onion": {"timeout": 4}}
    v = sc.clearnet_verdicts(tally)
    # §5BL: four timeouts of an engine that faster ones cut off are no evidence; ten are
    assert set(v) == {"yandex", "brave"}
    assert sc.clearnet_verdicts({"brave_onion": {"timeout": 10}}) == {"brave_onion": {"results": 0, "tried": 10}}


def test_redirect_target_needs_two_v3_onions():
    assert sc._V3_ONION_RE.match(NEW) and not sc._V3_ONION_RE.match("example.com")


def test_review_a_code_fix_wins_over_a_stale_adoption_and_a_dead_adoption_is_dropped(monkeypatch, tmp_path):
    from ghost_agent.tools import darkweb_search as d
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    monkeypatch.delenv("GHOST_ONION_ENGINES", raising=False)
    builtin = [{"name": "e", "url": f"http://{OLD}/s?q={{q}}", "index": "e"}]
    monkeypatch.setattr(d, "_DEFAULT_ONION_ENGINES", builtin)
    st = _st()
    st["overrides"]["e"] = {"url": f"http://{NEW}/s?q={{q}}", "from_url": f"http://{OLD}/s?q={{q}}"}
    sc.save_state(st)
    assert NEW in d._load_engines()[0]["url"]                       # adoption applies
    monkeypatch.setattr(d, "_DEFAULT_ONION_ENGINES", [dict(builtin[0], url="http://" + "c" * 56 + ".onion/s?q={q}")])
    assert "c" * 56 in d._load_engines()[0]["url"]                  # the code changed: the stale adoption is ignored
    monkeypatch.setattr(d, "_DEFAULT_ONION_ENGINES", builtin)

    async def qe(e, q, proxy):
        return [1] if OLD in e["url"] else []                       # the adopted address died, the built-in lives
    out = asyncio.run(sc._probe_darkweb("socks5h://x", query_engine=qe, redirect_target=lambda *a: asyncio.sleep(0, "")))
    assert out["e"].get("drop") is True
    msgs = sc.apply_run(st, out, {}, now=1)
    assert "e" not in st["overrides"] and any("dropped" in m for m in msgs)


def test_an_upstream_error_reply_gets_no_sources_footer():
    from ghost_agent.core.link_grounding import reply_takes_sources
    err = ("CRITICAL: Upstream error 503 — the model server could not answer this time. Please try again in a "
           "moment. [ATTEMPT_ABORTED_UPSTREAM]")
    assert not reply_takes_sources(err, "get today's top 3 headlines")
    assert reply_takes_sources("Here are today's top three headlines, with what each story says. " * 3,
                               "get today's top 3 headlines")


def test_live_the_canary_bypasses_open_breakers_and_retries_a_miss(monkeypatch, tmp_path):
    """Live 12-10 22:40: open circuit breakers made three engines report 0 results in 0.05 s."""
    from ghost_agent.tools import darkweb_search as d
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    monkeypatch.delenv("GHOST_ONION_ENGINES", raising=False)
    monkeypatch.setattr(d, "_DEFAULT_ONION_ENGINES", [{"name": "e", "url": f"http://{OLD}/s?q={{q}}", "index": "e"}])
    calls = []

    async def qe(e, q, proxy, bypass_breaker=False):
        calls.append(bypass_breaker)
        return [1] if len(calls) == 2 else []          # first try misses, the retry answers
    out = asyncio.run(sc._probe_darkweb("socks5h://x", query_engine=qe, redirect_target=lambda *a: asyncio.sleep(0, "")))
    assert out["e"]["results"] == 1 and calls == [True, True]
    monkeypatch.setattr(d, "_breaker_should_skip", lambda name: True)
    seen = []

    async def fake_attempts(*a, **k):
        seen.append(1)
        return []
    r = asyncio.run(d._query_engine({"name": "e", "url": "http://x/?q={q}", "index": "e"}, "q", "socks5h://x"))
    assert isinstance(r, d._BreakerSkipped)            # ordinary searches still honour the breaker


def test_live_the_canary_routes_dns_through_tor(monkeypatch, tmp_path):
    """Live 12-10 23:04: the agent's proxy is socks5:// (local DNS) — onions never resolved, all engines 0."""
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    seen = []

    async def fake(proxy, *a, **k):
        seen.append(proxy)
        return {}
    monkeypatch.setattr(sc, "_probe_darkweb", fake)
    monkeypatch.setattr(sc, "clearnet_tally", lambda *a, **k: {})
    asyncio.run(sc.run_once_async("socks5://127.0.0.1:9050"))
    assert seen and seen[0].startswith("socks5h://")
