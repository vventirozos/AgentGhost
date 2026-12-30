"""§5BL: web_search, the first reader's findings. Every engine is a fake; nothing leaves the machine."""
import asyncio
import datetime
import html
import json
import re
import time
from urllib.parse import parse_qs, urlparse

import pytest

import ghost_agent.tools.search as S
from ghost_agent.core import fetch_memo, link_grounding as LG
from ghost_agent.memory import search_canary as canary
from ghost_agent.utils.stylometry import scrub_query
from tests.test_5au_context import LIVE, loop, text_of, u  # noqa: F401 (loop: the fixture)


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
    monkeypatch.setattr(S, "OTHER_HALF_WAIT_S", 0.4, raising=False)
    web.says["sp"] = lambda q: (0, sp(BLOG)) if q.get("with_date") else (5, sp(MUSEUM))
    web.says["4g"] = (5, g4(MUSEUM))
    out, took = ask("kos museum opening hours today")
    assert BLOG[1] in out and MUSEUM[1] not in out and took < 2.0
    assert "An older page that is still valid" in out


def test_no_wait_when_nobody_can_bring_the_other_half(web, monkeypatch):
    """Fails where the wait runs its full time although only engines of the same half are still out."""
    monkeypatch.setattr(S, "OTHER_HALF_WAIT_S", 5.0, raising=False)
    web.says["sp"] = lambda q: (0, (403, "no")) if q.get("with_date") else (0.05, sp(MUSEUM))
    web.says["4g"] = (4, g4(MUSEUM))
    assert ask("kos museum opening hours today")[1] < 2.0


def test_a_search_without_a_date_word_ends_with_its_first_batch(web, monkeypatch):
    """Fails where the wait for a second half also slows the searches that have no limit."""
    monkeypatch.setattr(S, "OTHER_HALF_WAIT_S", 5.0, raising=False)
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
    ("iphone 18 price", ["18"]), ("mayor 12 votes", ["12"]),
    ("mysql 8.0.45 release notes", ["8.0.45"]), ("mariadb 10.11.15 bug", ["10.11.15"]), ("linux kernel 6.12.63", ["6.12.63"]),
    ("python 3.13.11 changelog", ["3.13.11"]), ("iphone 17 best price", ["17"]), ("windows 11 best antivirus", ["11"]),
    ("postgresql 18 top features", ["18"]), ("macos 27 may update", ["27"]), ("apple macos 27 may update", ["27"]), ("iphone 17 june", ["17"]),
    ("postgresql 19 december 2026", ["19"]), ("ferry kos 31.12.2026", []), ("ferry kos 5 may 2027", [])])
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
    monkeypatch.setattr(S, "WEB_READ_SECOND_WAIT_S", 0.3, raising=False)
    out, took = _pages(monkeypatch, "fuel price per litre " * 60, 6)
    assert took < 2.0 and "https://p.example.com/1" in out and "not loaded within 0.3s" in out


def test_a_page_of_no_use_does_not_shorten_the_wait(monkeypatch):
    """Fails where a stub that loads first starts the short wait: the page with the answer would be cut off."""
    monkeypatch.setattr(S, "WEB_READ_SECOND_WAIT_S", 0.1, raising=False)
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
    # the page answers in other words ("relocate", "to-do list"): each wave turns the batch down
    row = ("Relocation to-do list", "https://h.example.com/", "Everything to do before you relocate: utilities, mail, boxes and movers.")
    web.says["sp"], web.says["4g"] = (0, sp(row)), (0, g4(row))
    out, _ = ask("moving house checklist")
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
    assert [u for u in ADS if not LG.is_ad_click_url(u)] == [] and [u for u in NO_ADS if LG.is_ad_click_url(u)] == []


@pytest.mark.parametrize("engine", ["sp", "4g"])
def test_an_ad_is_no_result_of_any_engine(web, engine):
    """Fails where an engine hands an advertisement on: it became the only source under an answer about a museum."""
    ad = ("Kos museum opening hours tickets", ADS[0], "Kos museum opening hours, book now")
    web.says[engine] = (0, (g4 if engine == "4g" else sp)(ad, MUSEUM))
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
    assert S.page_read_skip_reason(ADS[0]) and not LG.is_public_source_url(ADS[0]) and LG.is_public_source_url(MUSEUM[1])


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
    ('("hot standby") x', ["hot standby"]), ('"hot standby","wal keep" x', ["hot standby", "wal keep"]),
    ('"hot site:x.org" y', []), ('27" monitor or 32" monitor', []), ("5'10\" and 6'2\" height", [])])
def test_what_counts_as_a_phrase(query, phrases):
    """Fails where one ordinary quoted word starts an exact search that can only lose results."""
    assert S.exact_phrases(query) == phrases


def test_the_scrub_leaves_an_exact_phrase_alone():
    """Fails where the polite words are taken out of an error message: the exact phrase then stands on no page."""
    assert '"connection lost, please try again"' in scrub_query('please "connection lost, please try again" fix')
    assert "“connection lost, please try again”" in scrub_query("“connection lost, please try again” fix")
    assert "please" not in scrub_query("please fix kos wifi")


def test_a_phrase_and_a_plain_search_have_their_own_cache_entry(web):
    """Fails where the plain search gets the kept answer of the exact one."""
    web.says["sp"] = (0, sp(HSF_BLOG))
    ask('"hot standby feedback" vacuum')
    assert "exact phrase" not in ask("hot standby feedback vacuum")[0]


# ── a report after the context was folded ──────────────────────────────

RKEY = ("deep_research", "kos ferries", "", "")
REPORT = "\n".join(f"### SOURCE: https://s{i}.example.com/\nfact {i} about the ferries of Kos: {'word ' * 160}end {i}." for i in range(20))


def _asked_again(messages, report=REPORT):
    memo = {}
    fetch_memo.remember(memo, RKEY, report)
    fetch_memo.forget_folded(memo, messages, RKEY)
    return memo, fetch_memo.repeat_result(memo, RKEY)


def _tool(text):
    return {"role": "tool", "name": "deep_research", "content": text}


def test_a_folded_report_is_given_whole_again():
    """Fails where a repeat gets the first 2,000 characters although the folding took the report out of the context."""
    from ghost_agent.core.context_manager import ContextManager
    folded = ContextManager()._summarize_tool_output(_tool(REPORT))
    assert "end 10." not in folded["content"]
    for messages in ([folded], [], [_tool(REPORT[:5000] + "\n[... 9 chars dropped by context budget enforcement ...]\n" + REPORT[-900:])],
                     [{"role": "user", "content": REPORT}]):
        assert REPORT in _asked_again(messages)[1]


def test_a_report_that_still_stands_is_not_sent_twice():
    """Fails where every repeat brings the whole report again: a note after it, or the repeat itself, counts as gone."""
    memo, again = _asked_again([_tool(REPORT + "\n\n[Note: saved]")])
    assert "fact 19" not in again and "From the earlier result" in again
    _, whole = _asked_again([])
    fetch_memo.forget_folded(memo, [_tool(whole)], RKEY)
    assert "fact 19" not in fetch_memo.repeat_result(memo, RKEY)


def test_a_very_long_report_keeps_both_ends():
    """Fails where a report the agent cuts in the middle is called folded each time, or fills the context again."""
    long = "".join(f"line {i} of the report\n" for i in range(9000))
    in_context = long[:45000] + "\n...[TRUNCATED]...\n" + long[-45000:]
    assert "line 8999" not in _asked_again([_tool(in_context)], long)[1]
    assert "line 8999" in _asked_again([_tool(long[:90000])], long)[1]              # its end is gone
    again = _asked_again([], long)[1]
    assert "line 0 " in again and "line 8999" in again and len(again) < fetch_memo.WHOLE_CHARS + 1000


def test_other_calls_do_not_look_at_the_conversation():
    """Fails where each tool call of a long conversation reads every message."""
    class Loud(list):
        def __iter__(self):
            raise AssertionError("read")
    memo = {}
    fetch_memo.remember(memo, RKEY, REPORT)
    for key in (None, ("web_search", "kos ferries", "", ""), ("deep_research", "other", "", "")):
        fetch_memo.forget_folded(memo, Loud(), key)


# ── the wanted site's own pages ────────────────────────────────────────

def test_a_page_of_the_wanted_site_is_never_off_topic(web):
    """Fails where the museum's own home page, in Greek, is hidden from a search inside the museum's site."""
    home = ("Αρχική | Μουσείο | Επίσημος ιστοχώρος", "https://museum.example.org/", "Καλώς ήρθατε στο μουσείο")
    hours = [(f"Opening hours {i}", f"https://museum.example.org/h{i}", "opening hours of the museum") for i in range(4)]
    web.says["4g"] = (0, g4(home, *hours))
    out, _ = ask("site:museum.example.org opening hours tickets")
    assert "omitted as off-topic" not in out and out.index(hours[3][1]) < out.index("https://museum.example.org/]")
    S._SEARCH_CACHE.clear()
    web.says["4g"] = (0, g4(home))
    out, _ = ask("site:museum.example.org opening hours tickets")
    assert "[Limited to museum.example.org.]" in out and home[0] in out and S.LOW_RELEVANCE_NOTE not in out


@pytest.mark.parametrize("words,row", [
    ("opening hours tickets", ("Welcome", "https://museum.example.org/", "Plan your visit")),
    ("moving house checklist", ("Relocation to-do list", "https://museum.example.org/", "Everything to do before you relocate: "
                                "utilities, mail, boxes and movers, week by week."))])
def test_a_batch_of_the_wanted_site_wins_at_once(web, words, row):
    """Fails where the site's answer holds no word of the question: it was thrown away, or waited 3 s for a better one."""
    web.says["4g"] = (0, g4(row))
    web.says["br"] = (6, sp())
    out, took = ask(f"site:museum.example.org {words}")
    assert "[Limited to museum.example.org.]" in out and row[2] in out and took < 2.0


def test_the_sites_unmatched_pages_stand_last():
    """Fails where a page that matches no word stands above those that answer."""
    rows = [{"title": "Welcome", "href": "https://port.example.org/", "body": "Plan your visit"}]
    rows += [{"title": f"kos ferry timetable {i}", "href": f"https://port.example.org/{i}", "body": ""} for i in range(4)]
    kept = S._prune_report("kos ferry timetable", rows, ["port.example.org"])[0]
    assert [r["title"] for r in kept][-1] == "Welcome" and len(kept) == 5


def test_other_sites_are_still_judged():
    """Fails where a `site:` in the query lets every off-topic row through."""
    rows = [{"title": f"kos ferry timetable {i}", "href": f"https://e.example.com/{i}", "body": ""} for i in range(3)]
    rows.append({"title": "Garden chairs", "href": "https://chairs.example.com/", "body": "wood"})
    kept, low, note = S._prune_report("kos ferry timetable", rows, ["port.example.org"])
    assert len(kept) == 3 and "Garden chairs" in note and not low


# ── names with a dot ───────────────────────────────────────────────────

RELEASES = {"title": "Releases · nodejs/node - GitHub", "href": "https://github.com/nodejs/node/releases", "body": "Contribute to nodejs/node development."}


def _passes(query, row):
    return S._score_rows(query, [row])[0][2]


def test_a_name_with_a_dot_is_found_joined():
    """Fails where "node.js" is only the word "node": the project's own releases page was hidden, twice, live."""
    assert _passes("latest stable node.js version", RELEASES)
    assert _passes("asp.net session timeout default value setting", {"title": "ASPNET timeout", "href": "https://x.example.com/", "body": ""})
    assert not _passes("latest stable node.js version", {"title": "Garden nodes", "href": "https://x.example.com/", "body": "a node of the plant"})
    assert not _passes("latest stable node.js version", {"title": "Renodejsing", "href": "https://x.example.com/", "body": ""})
    assert not _passes("latest stable node.js version", {"title": "Renodejs", "href": "https://x.example.com/", "body": ""})


@pytest.mark.parametrize("query,names", [("node.js 26", ["node.js"]), ("python 3.14 e.g. now", []), ("kos v1.2 end. next", []),
                                         ("ubuntu 2026.12 notes", []), ("ASP.NET core", ["asp.net"]), ("vue.js vs next.js", ["vue.js", "next.js"])])
def test_what_is_a_dotted_name(query, names):
    """Fails where a version number or the end of a sentence is read as a name."""
    assert S._dotted_names(query) == names


def test_the_name_never_costs_a_page_its_place():
    """Fails where the joined form is one more word to miss: a page with two words of six fell under the limit."""
    row = {"title": "memory leak", "href": "https://x.example.com/", "body": ""}
    assert _passes("node.js memory leak worker threads debugging", row)


@pytest.mark.asyncio
@pytest.mark.parametrize("fold", [True, False])
async def test_the_request_loop_gives_a_folded_report_back(loop, monkeypatch, fold):
    """Fails where the loop answers the repeat without looking whether the report is still in the conversation."""
    from unittest.mock import AsyncMock
    from ghost_agent.core.context_manager import ContextManager
    from ghost_agent.tools.outcome import ToolOutcome
    r = loop(LIVE)
    research = AsyncMock(side_effect=lambda **k: ToolOutcome.ok(REPORT))
    r.agent.available_tools = {"deep_research": research}
    if fold:
        monkeypatch.setattr(ContextManager, "compress_if_needed", lambda self, messages, *a, **k: [
            self._summarize_tool_output(m) if m.get("role") == "tool" and "ALREADY READ" not in str(m.get("content")) else m for m in messages])
    call = [("deep_research", {"query": "kos ferries"})]
    r.script = [call, call, "They leave at nine."]
    assert await r.ask([u("Research the ferries of Kos.")]) == "They leave at nine."
    assert research.call_count == 1
    before, mark, last = text_of(r.sent[-1]).rpartition("ALREADY READ")
    assert mark and ("end 19." in last) is fold and ("end 10." in before) is not fold


# ── the second reader's points ─────────────────────────────────────────

def test_the_page_of_the_asked_version_is_shown():
    """Fails where "8.0.45" is read as a date: the page of that version stood ninth of nine, and eight are shown."""
    rows = [{"title": f"MySQL 8.0.{n} release notes", "href": f"https://a.example.com/{n}", "body": ""} for n in (31, 28, 22, 45)]
    assert S.rank_on_topic("mysql 8.0.45 release notes", rows)[0]["title"] == "MySQL 8.0.45 release notes"


def test_a_subdomain_is_the_site_and_a_name_that_ends_alike_is_not(web):
    """Fails where `site:python.org` drops docs.python.org, or takes notpython.org for it."""
    web.says["4g"] = (0, g4(("Asyncio gather", "https://docs.python.org/3/a", "asyncio gather docs"),
                            ("Asyncio gather", "https://notpython.org/a", "asyncio gather docs")))
    out, _ = ask("site:python.org asyncio gather docs")
    assert "https://docs.python.org/3/a" in out and "notpython.org" not in out


def test_the_first_line_counts_the_rows_that_are_listed(web):
    """Fails where "No result is from example.com itself" stands above rows of example.com."""
    row = ("Relocation to-do list", "https://h.example.com/m", "Everything to do before you relocate: utilities, mail, boxes and movers.")
    web.says["sp"] = (0, sp(row))
    out, _ = ask("site:example.com moving house checklist")
    assert row[1] in out and "No result is from" not in out and "The results from example.com are listed first." in out
    news = ("Rich list billionaires 2026", "https://www.forbes.com/rich", "rich list billionaires ranking")
    web.says["sp"] = (0, sp(news))
    out, _ = ask("site:forbes.com rich list billionaires")
    assert news[1] in out and "No result is from" not in out


def test_a_strict_search_nobody_answers_is_given_up(web, monkeypatch):
    """Fails where a hanging engine holds a `site:` search for its whole timeout, and once more for the phrase."""
    monkeypatch.setattr(S, "STRICT_WAVE_S", 0.4, raising=False)
    monkeypatch.setattr(S, "STRICT_TURN_S", 0.3, raising=False)
    hang = lambda q: (20, g4()) if "site:" in str(q) or '"' in str(q.get("s")) else (0, g4(HSF_BLOG))
    web.says["4g"], web.says["br"] = hang, (20, sp())
    out, took = ask('site:postgresql.org "hot standby feedback" setting')
    assert took < 2.5 and HSF_BLOG[1] in out and sum("site:" in w for w in web.words("4g")) == 2
    assert "got no answer from the engines that can do it, so the quotes were dropped. The search inside postgresql.org got no " \
           "answer from the engines that can do it, so all sites were searched." in out


def test_an_empty_answer_does_not_hurry_the_others(web):
    """Fails where one engine's "empty" at 1 s cuts off the engine that brings the site's 10 rows at 5 s (live: 9 of 24
    `site:` searches lost their results)."""
    rows = [("Hot standby feedback", f"https://www.postgresql.org/docs/{i}", "hot standby feedback setting") for i in range(10)]
    first = []

    def fourget(q):
        first.append(q)
        return (1, g4()) if len(first) == 1 else (5, g4(*rows))
    web.says["4g"], web.says["br"] = fourget, (1, sp())
    out, took = ask("site:postgresql.org hot standby feedback")
    assert "[Limited to postgresql.org.]" in out and rows[0][1] in out and 4.5 < took < 7


def test_a_strict_wave_ends_when_every_circuit_has_ended(web):
    """Fails where the wave sits out its whole time although all of them have said "nothing"."""
    web.says["4g"], web.says["br"], web.says["sp"] = (0.2, g4()), (0.2, sp()), (0, sp(HSF_BLOG))
    out, took = ask("site:postgresql.org hot standby feedback")
    assert took < 2.5 and "found nothing usable, so all sites were searched." in out


def test_a_cut_off_engine_is_not_booked_as_failed(web, monkeypatch, tmp_path):
    """Fails where our own cap counts as a timeout of the engine: enough of them bench a healthy one."""
    monkeypatch.setattr(S, "STRICT_WAVE_S", 0.2, raising=False)
    web.says["4g"] = web.says["br"] = (5, g4(HSF))
    st = {}
    asyncio.run(S._race_search_wave("hot standby feedback", "socks5://127.0.0.1:9", 20, stats=st, strict=S.StrictAsk(("postgresql.org",))))
    assert not st.get("engines") and "fourget" in st["unfinished"]


@pytest.mark.parametrize("query,there,gone", [
    ("site:postgresql.org OR site:example.com hot standby feedback", ["[Limited to postgresql.org or example.com.]"], ["OR/AND", "[Note:"]),
    ("site:postgresql.org -site:blog.example.com hot standby feedback",
     ["[Limited to postgresql.org.]", "`-site:blog.example.com` was removed before the search", "NOT filtered by it"], ["limited to (or", "listed first"]),
    ("site:facebook.com OR site:postgresql.org hot standby feedback",
     ["[Pages of facebook.com cannot be read over Tor and are left out. Limited to postgresql.org.]"], ["facebook.com or", "OR/AND"]),
    ('site:postgresql.org "hot standby feedback"', ["[Limited to postgresql.org. Searched for the exact phrase"], ["listed first"])])
def test_the_lines_about_operators_do_not_contradict_each_other(web, query, there, gone):
    """Fails where one line says "limited to" and the next that the results are not, or names a site nobody was asked for."""
    web.says["4g"] = (0, g4(HSF, HSF_BLOG))
    out, _ = ask(query)
    assert [t for t in there if t not in out] == [] and [g for g in gone if g in out] == []


@pytest.mark.parametrize("anonymous", [False, True])
def test_an_or_between_phrases_is_no_search_word(web, anonymous):
    """Fails where the engines are asked for the word "or"."""
    web.says["sp"] = (0, sp(HSF))
    out, _ = ask('"hot standby" OR "standby feedback" setting', anonymous=anonymous)
    assert set(web.words("sp")) == {'"hot standby" "standby feedback" setting'} and "OR/AND" in out


def test_a_phrase_in_brackets_is_sent_whole(web):
    """Fails where ("hot standby feedback") loses its quotes and nothing says so, or sends the brackets along."""
    web.says["sp"] = (0, sp(HSF))
    ask('("hot standby feedback") vacuum', anonymous=True)
    assert set(web.words("sp")) == {'"hot standby feedback" vacuum'}


def test_one_page_of_the_site_does_not_vouch_for_the_others(web):
    """Fails where a single row of the wanted site takes the low-relevance label off the rows of other sites."""
    junk = [("Garden slot machines", f"https://g{i}.example.com/", "casino and garden news of the week") for i in range(3)]
    web.says["sp"] = (0, sp(*junk, ("Home", "https://www.wanted.example.org/", "welcome to our site")))
    out, _ = ask("site:wanted.example.org replication slot wal retention limit")
    assert out.index("wanted.example.org/]") < out.index(S.LOW_RELEVANCE_NOTE) < out.index("https://g0.example.com/")
    assert out.count("### ") == len(set(re.findall(r"### (\d+)", out)))


def test_poor_rows_beside_the_sites_page_are_still_called_poor():
    """Fails where the site's one page makes the whole list count as a good one: it is kept, read and trusted."""
    q = "replication slot wal retention limit"
    rows = [{"title": "Garden slot machines", "href": f"https://g{i}.example.com/", "body": "casino and garden news"} for i in range(4)]
    home = {"title": "Home", "href": "https://www.wanted.example.org/", "body": "welcome"}
    kept, low, _ = S._prune_report(q, rows + [home], ["wanted.example.org"])
    assert low and home in kept
    assert S._prune_report(q, [home], ["wanted.example.org"])[1] is False


@pytest.mark.parametrize("query,note", [
    ('"hot standby feedback" setting filetype:pdf', "`filetype:pdf` removed.]"),
    ('"hot standby feedback" OR vacuum setting', "OR/AND removed.]"),
    ("hot standby feedback setting inurl:docs", "`inurl:docs` removed.]")])
def test_the_operator_note_says_what_was_removed_and_no_more(web, query, note):
    """Fails where the first line says "searched for the exact phrase" and the last "phrases are not exact", or `inurl:`
    is told twice."""
    web.says["sp"] = (0, sp(HSF))
    out, _ = ask(query)
    assert out.endswith(note) and out.count("[Note:") == 1 and "not exact" not in out


def test_a_snippet_from_the_site_counts(web):
    """Fails where "No result is from forbes.com itself" stands above a forbes.com snippet."""
    web.says["sp"] = (0, sp(("Rich list billionaires explained", "https://blog.example.com/r", "rich list billionaires ranking"),
                            ("Rich list billionaires 2026", "https://www.forbes.com/rich", "rich list billionaires ranking")))
    out, _ = ask("site:forbes.com rich list billionaires")
    assert "https://www.forbes.com/rich" in out and "https://blog.example.com/r" in out
    assert "No result is from" not in out and "From forbes.com itself there are only the search snippets at the end." in out


@pytest.mark.parametrize("down", ["refused", "hangs"])
def test_an_engine_without_a_turn_is_still_asked_for_the_site(web, monkeypatch, down):
    """Fails where 4get, the only engine for a phrase inside a site, is down and Brave is never asked for the site."""
    monkeypatch.setattr(S, "STRICT_WAVE_S", 0.5)
    web.says["4g"] = None if down == "refused" else (20, g4(HSF))
    answered = []

    async def onion(query, proxy, timeout, max_results=20, **k):
        answered.append(query)
        return [{"title": HSF[0], "href": HSF[1], "body": HSF[2]}]
    monkeypatch.setattr(S, "_brave_onion_search", onion)
    out, took = ask('site:postgresql.org "hot standby feedback" setting')
    assert answered == ["hot standby feedback setting site:postgresql.org"] and took < 2.5
    assert all('"' in w for w in web.words("4g"))          # 4get is not asked a second time
    assert "so the quotes were dropped. Limited to postgresql.org.]" in out and HSF[1] in out
