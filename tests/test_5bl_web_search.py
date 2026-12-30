"""§5BL: web_search, the first reader's findings. Every engine is a fake; nothing leaves the machine."""
import asyncio
import datetime
import html
import json
import time
from urllib.parse import parse_qs, urlparse

import pytest

import ghost_agent.tools.search as S
from ghost_agent.core import fetch_memo
from ghost_agent.core.link_grounding import is_ad_click_url, is_public_source_url
from ghost_agent.memory import search_canary as canary
from ghost_agent.utils.stylometry import scrub_query


def sp(*rows):
    return 200, "<html>" + "".join(
        f'<div class="result"><a class="result-title" href="{u}">{html.escape(t)}</a><p class="description">{html.escape(b)}</p></div>'
        for t, u, b in rows) + "</html>"


def g4(*rows, **extra):
    return 200, json.dumps({"status": "ok", "web": [{"title": t, "url": u, "description": b, **extra} for t, u, b in rows]})


class Web:
    """The fake engines: name → (delay, answer) or a callable of the request's parameters."""

    def __init__(self):
        self.asked, self.says = [], {}

    async def fetch(self, url, proxy, timeout, **_k):
        host, q = urlparse(url).hostname or "", parse_qs(urlparse(url).query)
        name = "sp" if "startpage" in host else "wk" if "wikipedia" in host else "br" if "brave" in host else "4g"
        self.asked.append((name, q))
        said = self.says.get(name)
        if said is None:
            raise ConnectionError("connect refused")
        delay, (status, body) = said(q) if callable(said) else said
        await asyncio.sleep(delay)
        return status, body, ""

    def words(self, name):
        return [(q.get("query") or q.get("s") or q.get("q") or [""])[0] for n, q in self.asked if n == name]


@pytest.fixture
def web(monkeypatch, tmp_path):
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    monkeypatch.setenv("GHOST_SEARCH_ENGINES_OFF", "duckduckgo,brave,yahoo")
    monkeypatch.delenv("GHOST_SEARCH_NO_NETWORK", raising=False)
    w = Web()
    monkeypatch.setattr(S, "_direct_fetch", w.fetch)
    monkeypatch.setattr(S, "_proxy_reachable", lambda *a, **k: True)
    S._SEARCH_CACHE.clear()
    yield w
    S._SEARCH_CACHE.clear()


def ask(query, **k):
    t = time.monotonic()
    out = str(asyncio.run(S.tool_search(query, tor_proxy="socks5://127.0.0.1:9", **{"anonymous": False, **k})))
    return out, time.monotonic() - t


BLOG = ("Things to do in Kos today", "https://blog.example.com/today", "Kos museum today, a walk in town")
MUSEUM = ("Archaeological Museum of Kos - opening hours", "https://museum.example.org/kos", "Kos museum opening hours 08:30-15:30")
HSF = ("Hot standby feedback", "https://www.postgresql.org/docs/hot", "hot standby feedback setting")
HSF_BLOG = ("Hot standby feedback explained", "https://blog.example.com/hsf", "hot standby feedback in practice")


# ── 1: the off-topic rule ──────────────────────────────────────────────

def test_a_short_word_is_found_in_its_plural():
    """Fails where "rate" is looked for only as a whole word: the bank's own page "Key ECB interest rates" was hidden."""
    row = {"title": "Key ECB interest rates", "href": "https://bank.example.org/", "body": ""}
    assert S.result_coverage(row, ["rate"]) == 1.0
    assert S.result_coverage({"title": "Two boxes", "body": ""}, ["box"]) == 1.0
    assert S.result_coverage({"title": "a ratel in the zoo", "body": ""}, ["rate"]) == 0.0


def test_a_hidden_row_is_named_with_its_address():
    """Fails where the note gives titles only: the model cannot open a page that was hidden by mistake."""
    q = "postgresql hot standby feedback vacuum"
    rows = [{"title": f"postgresql hot standby feedback vacuum {i}", "href": f"https://e.example.com/{i}", "body": ""} for i in range(4)]
    rows.append({"title": "Garden chairs", "href": "https://chairs.example.com/a?b=1", "body": "wood"})
    note = S._prune_report(q, rows)[2]
    assert "Garden chairs <https://chairs.example.com/a?b=1>" in note
    assert S._title_and_address({"title": "T", "href": "https://x.example.com/" + "a" * 400}) == "T"


# ── 2: "today" ─────────────────────────────────────────────────────────

def test_a_page_that_never_changes_is_found_for_today(web):
    """Fails where every circuit asks with the limit: one blog post of today won and the museum's own page was missing."""
    web.says["sp"] = lambda q: (0, sp(BLOG)) if q.get("with_date") else (0.1, sp(MUSEUM))
    out, took = ask("kos archaeological museum opening hours today")
    assert sorted(bool(q.get("with_date")) for n, q in web.asked if n == "sp") == [False, True]
    assert out.index(BLOG[1]) < out.index(MUSEUM[1])
    assert "result(s) 1: from a search limited to the last week. Result(s) 2: from the same search without that limit" in out
    assert took < 1.5


def test_the_other_half_is_waited_for_two_seconds_at_most(web, monkeypatch):
    """Fails where the wave waits for the slow half until its own timeout: a search with good recent rows would take 10 s."""
    monkeypatch.setattr(S, "OTHER_HALF_WAIT_S", 0.4)
    web.says["sp"] = lambda q: (0, sp(BLOG)) if q.get("with_date") else (5, sp(MUSEUM))
    web.says["4g"] = (5, g4(MUSEUM))
    out, took = ask("kos museum opening hours today")
    assert BLOG[1] in out and MUSEUM[1] not in out and took < 2.0
    assert "An older page that is still valid" in out


def test_no_wait_when_nobody_can_bring_the_other_half(web, monkeypatch):
    """Fails where the wait runs its full time although every other attempt has already failed."""
    monkeypatch.setattr(S, "OTHER_HALF_WAIT_S", 5.0)
    web.says["sp"] = lambda q: (0.05, sp(BLOG)) if q.get("with_date") else (0, (403, "no"))
    assert ask("kos museum opening hours today")[1] < 2.0


def test_a_search_without_a_date_word_ends_with_its_first_batch(web, monkeypatch):
    """Fails where the wait for a second half also slows the searches that have no limit."""
    monkeypatch.setattr(S, "OTHER_HALF_WAIT_S", 5.0)
    web.says["sp"] = (0, sp(MUSEUM))
    web.says["4g"] = (4, g4(MUSEUM))
    out, took = ask("kos museum opening")
    assert took < 2.0 and "NOTE: result" not in out and "date limit" not in out


def test_rows_of_any_age_are_among_the_eight_shown():
    """Fails where the recent rows come first without an end: eight of them fill the list."""
    fresh = [{"title": f"f{i}", "href": f"https://f.example.com/{i}"} for i in range(9)]
    rows = S.join_periods(fresh, [dict(fresh[0]), {"title": "old", "href": "https://old.example.org/"}])
    assert [r["title"] for r in rows][:7] == ["f0", "f1", "f2", "f3", "f4", "old", "f5"] and len(rows) == 10
    assert "_period" not in fresh[0]
    assert S.page_read_order(rows)[1]["title"] == "old"


# ── 3, 4, 9: numbers, page reads, "yesterday" ──────────────────────────

@pytest.mark.parametrize("query,numbers", [
    ("train athens thessaloniki 10 january timetable", []), ("kos weather december 31 2026", []),
    ("ferry kos rhodes 2026-12-31", []), ("ferry kos 31/12/2026", []), ("train 10:30 athens", []), ("bus 7 pm kos", []),
    ("5 best restaurants rhodes", []), ("top 10 beaches kos", []),
    ("python 3.14 march 2026", ["3.14"]), ("decathlon 10 kg weights", ["10"]), ("postgresql 19 release date", ["19"]),
    ("iphone 18 price", ["18"]), ("mayor 12 votes", ["12"])])
def test_a_date_or_a_count_is_no_version(query, numbers):
    """Fails where a day of the month ranks pages: blogs with "10 tips" stood above the timetable."""
    assert S.query_numbers(query) == numbers


@pytest.mark.parametrize("query,read", [
    ("archaeological museum kos opening hours", True), ("post office kos phone number", True), ("kos weather", True),
    ("how tall is mount dikeos", True), ("how far is kos from bodrum", True),
    ("weather app tutorial", False), ("how high availability works tutorial", False)])
def test_everyday_facts_open_the_page(query, read):
    """Fails where opening hours are answered from a snippet that stops before them."""
    assert S.wants_page_read(query) is read


def test_yesterday_asks_for_recent_pages():
    """Fails where "earthquake kos yesterday" is searched without any limit and old earthquakes win."""
    assert S.freshness_timelimit("earthquake kos yesterday") == "w"
    assert S.freshness_timelimit("olympiacos match last night") == "w"
    assert S.freshness_timelimit("yesterdays bakery kos") is None


# ── 5: 4get's date ─────────────────────────────────────────────────────

NOW = 1798600000.0


@pytest.mark.parametrize("value,day", [
    (1795046400, "2026-11-19"), (1795046400.0, "2026-11-19"), ("1795046400", "2026-11-19"), ("2026-11-19T08:00:00Z", "2026-11-19"),
    (None, ""), (True, ""), ("yesterday", ""), ("2026-13-45", ""), (0, ""), (-5, ""), (12, ""), (NOW + 10 * 86400, ""),
    (float("nan"), ""), (float("inf"), ""), (10 ** 30, ""), ([1], ""), ({}, ""), (1795046400000, "")])
def test_only_a_clear_date_is_taken(value, day):
    """Fails where the instance sends null, text or nonsense and the row breaks or shows a wrong day."""
    assert S._result_date(value, now=NOW) == day


def test_the_date_is_shown(web):
    """Fails where 4get's date is thrown away: two news rows that contradict each other cannot be put in order."""
    old = int(datetime.datetime(2020, 1, 1, 12, tzinfo=datetime.timezone.utc).timestamp())
    web.says["4g"] = (0, g4(MUSEUM, date=old))
    assert "Dated 2020-01-01. Kos museum" in ask("kos museum opening")[0]


# ── 6: page reads ──────────────────────────────────────────────────────

def _pages(monkeypatch, first, second_delay):
    async def fetch(url, **_k):
        if url.endswith("/1"):
            return first
        await asyncio.sleep(second_delay)
        return "fuel price per litre " * 60
    monkeypatch.setattr(S, "helper_fetch_url_content", fetch)
    rows = [{"title": f"Fuel price {i}", "href": f"https://p.example.com/{i}", "body": "fuel price"} for i in (1, 2)]
    t = time.monotonic()
    return asyncio.run(S.read_top_pages("fuel price", rows, "socks5://127.0.0.1:9")), time.monotonic() - t


def test_a_hung_page_does_not_hold_the_answer(monkeypatch):
    """Fails where one page is read in 0.1 s and the other hangs: every such search took the whole 12 s."""
    monkeypatch.setattr(S, "WEB_READ_SECOND_WAIT_S", 0.3)
    out, took = _pages(monkeypatch, "fuel price per litre " * 60, 6)
    assert took < 2.0 and "https://p.example.com/1" in out and "not loaded within 0.3s" in out


def test_a_page_of_no_use_does_not_shorten_the_wait(monkeypatch):
    """Fails where a stub that loads first starts the short wait: the page with the answer would be cut off."""
    monkeypatch.setattr(S, "WEB_READ_SECOND_WAIT_S", 0.1)
    out, _ = _pages(monkeypatch, "stub", 0.6)
    assert "READ FROM PAGES" in out and "URL: https://p.example.com/2" in out


# ── 7: the engine check ────────────────────────────────────────────────

def _clear(**engines):
    v = canary.clearnet_verdicts(engines)
    return v


def test_one_failure_is_no_verdict():
    """Fails where a slow engine that a faster one always beats is called failing after a single connection error."""
    assert _clear(brave_onion={"timeout": 1, "unfinished": 200}) == {}
    assert _clear(yahoo={"blocked": 30})["yahoo"] == {"results": 0, "tried": 30}
    assert _clear(yahoo={"empty": canary.CLEAR_MIN_TRIED})["yahoo"]["results"] == 0
    assert _clear(yahoo={"low-relevance": 1, "blocked": 11})["yahoo"]["results"] == 1


# ── 8: the same search again ───────────────────────────────────────────

def _remembered(result, tool="web_search"):
    memo = {}
    fetch_memo.remember(memo, (tool, "q", "", ""), result)
    return next(iter(memo.values())) if memo else ""


def test_a_repeat_gives_the_read_pages_back():
    """Fails where the memo keeps the first 2,000 characters: the page text that held the answer was at the end."""
    listing = "\n\n".join(f"### {i}. Title\n{'snippet ' * 60}\n[Source: https://e.example.com/{i}]" for i in range(8))
    section = f"{S.WEB_READ_HEAD}\n\n[PAGE] Title\nURL: https://e.example.com/1\nThe price is 1.87 euro."
    kept = _remembered(f"{listing}\n\n{section}")
    assert "The price is 1.87 euro." in kept and len(kept) < fetch_memo.MEMO_HEAD_CHARS + len(section) + 40
    assert "1.87" not in _remembered(f"{listing}\n\n{section}", tool="deep_research")


# ── 10: nothing but off-topic batches ──────────────────────────────────

def test_off_topic_batches_are_listed_and_labelled(web):
    """Fails where engines answered with pages the rule turned down and the model is told that nothing was found."""
    web.says["sp"] = web.says["4g"] = (0, sp(("Kos hotels", "https://h.example.com/", "rooms")))
    web.says["4g"] = (0, g4(("Kos hotels", "https://h.example.com/", "rooms")))
    out, _ = ask("kos taxi fare airport")
    assert S.LOW_RELEVANCE_NOTE in out and "https://h.example.com/" in out and "ZERO" not in out
    assert not S._SEARCH_CACHE


# ── 11: OR / AND ───────────────────────────────────────────────────────

def test_only_a_capital_or_is_an_operator(web):
    """Fails where "bed and breakfast" is told that its operator was removed, or a scrubbed query loses the note."""
    assert S.removed_operator_note("bed and breakfast kos") == ""
    assert "OR/AND" in S.removed_operator_note("ferry OR boat kos")
    web.says["sp"] = (0, sp(("Ferry boat kos", "https://f.example.com/", "ferry boat kos")))
    assert "OR/AND" in ask("ferry OR boat kos", anonymous=True)[0]


# ── 12: advertisements ─────────────────────────────────────────────────

ADS = ["https://www.bing.com/aclick?ld=e8&u=aHR0cHM6&rlid=1", "https://bing.com/aclk?x=1", "https://duckduckgo.com/y.js?ad_domain=x",
       "https://www.googleadservices.com/pagead/aclk?sa=L", "https://ad.doubleclick.net/ddm/x", "https://www.google.com/aclk?sa=l",
       "https://www.google.co.uk/aclk?sa=l", "http://WWW.BING.COM/aclick?x", "https://r.search.yahoo.com/cbclk/abc"]
NO_ADS = ["https://www.bing.com/maps?q=kos", "https://learn.example.com/aclick", "https://notbing.com/aclick?x", "https://duckduckgo.com/about",
          "https://support.google.com/google-ads", "https://bing.com.example.org/aclick", "https://google.example.com/aclk"]


def test_ad_addresses_are_known_by_host_and_path():
    """Fails where a paid click address passes as a result, or a page that only looks like one is lost."""
    assert [u for u in ADS if not is_ad_click_url(u)] == [] and [u for u in NO_ADS if is_ad_click_url(u)] == []


@pytest.mark.parametrize("engine", ["sp", "4g", "br"])
def test_an_ad_is_no_result_of_any_engine(web, engine):
    """Fails where an engine hands an advertisement on: it became the only source under an answer about a museum."""
    ad = ("Kos museum opening hours tickets", ADS[0], "Kos museum opening hours, book now")
    web.says[engine] = (0, (g4 if engine == "4g" else sp)(ad, MUSEUM))
    if engine == "br":
        assert [r["href"] for r in S._filter_junk([{"title": ad[0], "href": ad[1], "body": ad[2]}, {"title": MUSEUM[0], "href": MUSEUM[1]}])] == [MUSEUM[1]]
        return
    out, _ = ask("kos museum opening")
    assert "aclick" not in out and MUSEUM[1] in out


def test_an_ad_in_yahoos_redirect_is_dropped_and_a_result_is_unwrapped():
    """Fails where Yahoo wraps Bing's ad in its own redirect: the library unwraps it AFTER its own check for ads."""
    from urllib.parse import quote
    from ddgs.engines.yahoo import Yahoo
    from ddgs.results import TextResult
    wrap = "https://r.search.yahoo.com/_ylt=A/RV=2/RE=1/RO=10/RU={}/RK=2/RS=x-"
    found = [TextResult(title="t", href=wrap.format(quote(u, safe="")), body="b") for u in (ADS[0], MUSEUM[1])]
    rows = [{"title": r.title, "href": r.href, "body": r.body} for r in Yahoo.post_extract_results(Yahoo.__new__(Yahoo), found)]
    assert [r["href"] for r in S._filter_junk(rows)] == [MUSEUM[1]]


def test_an_ad_is_never_opened_nor_named_as_a_source():
    """Fails where an ad that came in another way is opened, or stands in the list under the answer."""
    assert S.page_read_skip_reason(ADS[0]) and not is_public_source_url(ADS[0]) and is_public_source_url(MUSEUM[1])


# ── site: ──────────────────────────────────────────────────────────────

def test_site_is_asked_of_the_engines_that_can(web):
    """Fails where `site:` is removed: 7 of 60 rows came from the wanted site, with it 60 of 60."""
    web.says["4g"] = (0.05, g4(HSF, HSF_BLOG))
    web.says["sp"] = (0, sp(HSF_BLOG))
    out, _ = ask("site:postgresql.org hot standby feedback")
    assert "[Limited to postgresql.org.]" in out and HSF[1] in out and HSF_BLOG[1] not in out
    assert web.words("sp") == [] and all(w.endswith("site:postgresql.org") for w in web.words("4g"))
    assert "do not support site" not in out


def test_an_empty_site_search_is_widened_and_said(web):
    """Fails where the results of other sites are given as if the wanted site had answered."""
    web.says["4g"] = web.says["sp"] = None
    web.says["4g"], web.says["sp"] = (0, g4(HSF_BLOG)), (0, sp(HSF_BLOG))
    out, _ = ask("site:postgresql.org hot standby feedback")
    assert "The search inside postgresql.org found nothing usable, so all sites were searched." in out
    assert "No result is from postgresql.org itself: these are from other sites." in out and HSF_BLOG[1] in out


def test_a_site_nobody_answered_for_is_not_called_empty(web):
    """Fails where refused engines are reported as "nothing found" on that site, and that answer is kept for later."""
    web.says["sp"] = (0, sp(HSF, HSF_BLOG))
    out, _ = ask("site:postgresql.org hot standby feedback")
    assert "got no answer from the engines that can do it" in out and "The results from postgresql.org are listed first." in out
    assert out.index(HSF[1]) < out.index(HSF_BLOG[1]) and not S._SEARCH_CACHE


def test_strict_engines_are_the_ones_measured_or_read():
    """Fails where Startpage is asked a `site:` question (0 of 6 answered), or an engine that drops the words is."""
    all_ = ("startpage", "fourget", "brave_onion", "yahoo", "duckduckgo")
    assert S.strict_engines(S.StrictAsk(("a.org",)), all_) == ("fourget", "brave_onion", "yahoo", "duckduckgo")
    assert S.strict_engines(S.StrictAsk((), '"a b"'), all_) == ("startpage", "fourget")
    assert S.ddgs_sends_query_as_written("no-such-engine") is False


# ── exact phrases ──────────────────────────────────────────────────────

def test_a_phrase_is_asked_in_quotes(web):
    """Fails where the quotes are removed: half of the rows did not hold the error text that was asked for."""
    web.says["sp"] = (0, sp(HSF_BLOG))
    out, _ = ask('"hot standby feedback" vacuum')
    assert set(web.words("sp")) == {'"hot standby feedback" vacuum'} and web.words("br") == []
    assert 'Searched for the exact phrase "hot standby feedback".' in out


def test_a_phrase_that_finds_nothing_is_searched_without_quotes(web):
    """Fails where an exact phrase empties the search, or the result does not say that the quotes went."""
    web.says["sp"] = lambda q: (0, sp() if '"' in q["query"][0] else sp(HSF_BLOG))
    web.says["4g"] = (0, g4())
    out, _ = ask('"hot standby feedback" vacuum')
    assert 'for the exact phrase "hot standby feedback" found nothing usable, so the quotes were dropped' in out and HSF_BLOG[1] in out


@pytest.mark.parametrize("query,phrases", [
    ('"postgresql" vacuum', []), ('"hot standby" x', ["hot standby"]), ("“hot standby” x", ["hot standby"]),
    ('"hot site:x.org" y', []), ('27" monitor or 32" monitor', []), ("5'10\" and 6'2\" height", [])])
def test_what_counts_as_a_phrase(query, phrases):
    """Fails where one ordinary quoted word starts an exact search that can only lose results."""
    assert S.exact_phrases(query) == phrases


def test_the_scrub_leaves_an_exact_phrase_alone():
    """Fails where the polite words are taken out of an error message: the exact phrase then stands on no page."""
    assert '"connection lost, please try again"' in scrub_query('please "connection lost, please try again" fix')
    assert "please" not in scrub_query("please fix kos wifi")


def test_a_phrase_and_a_plain_search_have_their_own_cache_entry(web):
    """Fails where the plain search gets the kept answer of the exact one."""
    web.says["sp"] = (0, sp(HSF_BLOG))
    ask('"hot standby feedback" vacuum')
    assert "exact phrase" not in ask("hot standby feedback vacuum")[0]
