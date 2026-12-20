"""§4VZ: the fixes from the adversarial review of the `portfolio` tool and its `advise` action (2026-12-03).
Each test names the world where it fails: the behaviour the review observed. All data is fictional."""
import json
import math
import sys
import threading
from datetime import timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "interface" / "ibkr-service"))
sys.path.insert(0, str(ROOT / "tests"))

import advisor  # noqa: E402
import market  # noqa: E402
import service as svc  # noqa: E402
from test_4ti_ibkr_service import NOW, STATEMENT, FakeWeb, _chart  # noqa: E402
from test_4vh_advisor import CORE, END, _quote, _set, adv, adv_tool, crash, dated, to, wave  # noqa: E402,F401

DAY = 86400
SETTINGS = {"opportunity": 0.1, "max_drift": 0.25, "hot_z": -2.0, "hot_fall": -0.1}
D = lambda n: (END + timedelta(days=n)).isoformat()  # noqa: E731 - END is the day of NOW


def _hot(history, quote, meta=None, watch=("F",), now=NOW, **more):
    return advisor.advise(100.0, 0.0, [], {}, {"F": history}, list(watch), {"F": quote}, lambda c: 1.0, "EUR",
                          {**SETTINGS, **more}, now, history_meta=meta or {})


def _calm_then(last_moves):
    """A calm fund 12% under its high, then the given closes (as multiples of the last calm close)."""
    base = to(wave(), 100.0)
    base = [p * (0.88 if i > len(base) - 40 else 1.0) for i, p in enumerate(base)]
    return base + [base[-1] * m for m in last_moves]


# ---------------------------------------------------------------- "over 1 day" is one finished session

def test_a_bar_that_was_still_trading_when_fetched_is_not_a_close_the_next_day():
    """Observed: history fetched mid-session at 100, the fund closed that day at 93 and was unchanged the next
    morning, and the reply said "-7.0% over 1 day, 6.1 times its usual move"."""
    prices = _calm_then([1.0])                       # the stored last bar: yesterday's mid-session price
    history = dated(prices, END - timedelta(days=1))
    quote = {**_quote(prices[-1] * 0.93, "EUR"), "previous_session": D(-1)}   # today, unchanged from the real close
    meta = {"F": {"live": D(-1), "fetched": D(-1), "offset": 0}}
    a = _hot(history, quote, meta)
    assert a["hot"] == [] and a["near"] == [] and a["inexact"] == {"intraday": ["F"]}
    # the same data once the history was refetched after that session closed (no live mark): the true fall counts
    a = _hot(history, quote, {"F": {"live": None, "fetched": D(0), "offset": 0}})
    assert [c["symbol"] for c in a["hot"]] == ["F"] and not a["inexact"]


def test_a_quote_of_the_live_bars_own_session_replaces_it():
    """The bar is live only for its own session: a quote of that session is the price, so nothing is doubtful."""
    prices = _calm_then([0.80])                      # a stale mid-session snapshot, 20% down
    quote = {**_quote(prices[-2], "EUR"), "previous_session": D(-1)}
    a = _hot(dated(prices), quote, {"F": {"live": D(0), "fetched": D(0), "offset": 0}})
    assert not a["hot"] and not a["inexact"] and a["near"][0]["price"] == pytest.approx(prices[-2])


def test_a_history_behind_the_previous_session_is_never_called_one_day():
    """Observed: with the history's last bar 3 days back, two sessions' slide read "1 day -3.20%, z -2.11": hot."""
    prices = _calm_then([1.0])
    history = dated(prices, END - timedelta(days=3))
    quote = {**_quote(prices[-1] * 0.95, "EUR"), "previous_session": D(-1)}
    a = _hot(history, quote)
    assert a["hot"] == [] and a["inexact"] == {"behind": ["F"]}
    # the history reaches the session before the quote (a long weekend lay between): the same move is one day
    quote["previous_session"] = D(-3)
    a = _hot(history, quote)
    assert [c["symbol"] for c in a["hot"]] == ["F"]


def test_a_quote_without_its_previous_session_is_never_hot():
    """A quote stored by the old version has no previous session: the join can't be shown to be one day."""
    prices = _calm_then([1.0])
    quote = _quote(prices[-1] * 0.93, "EUR")
    del quote["previous_session"]
    a = _hot(dated(prices, END - timedelta(days=1)), quote)
    assert a["hot"] == [] and a["inexact"] == {"unknown": ["F"]}


def test_a_dividend_since_the_history_fetch_is_not_a_fall():
    """Observed: a calm fund 12.9% under its high, ex-dividend 2.5% today on a history fetched before it:
    "hot True, 1 day -2.50%, z -3.06"."""
    prices = _calm_then([1.0])
    history = dated(prices, END - timedelta(days=1))
    quote = {**_quote(prices[-1] * 0.95, "EUR"), "previous_session": D(-1), "events": [D(0)]}
    a = _hot(history, quote, {"F": {"live": None, "fetched": D(0), "offset": 0}})   # fetched ON the ex-day: unknown
    assert a["hot"] == [] and a["inexact"] == {"event": ["F"]}
    a = _hot(history, quote, {})                                                      # no fetch day at all
    assert a["inexact"] == {"event": ["F"]}
    # an old dividend, before a later fetch: the history is already adjusted for it
    quote["events"] = [D(-3)]
    a = _hot(history, quote, {"F": {"live": None, "fetched": D(-1), "offset": 0}})
    assert [c["symbol"] for c in a["hot"]] == ["F"]


def test_an_older_quote_never_cuts_newer_closes_off():
    """Observed: a quote from two days before the history's last bar deleted the two newer bars (-10%, -20%):
    "last used 11-04, price 49.37" while the history's last close was 39.39."""
    prices = _calm_then([0.9, 0.72])
    history = dated(prices)
    quote = {**_quote(prices[-3], "EUR"), "session": D(-2), "previous_session": D(-3)}
    a = _hot(history, quote)
    assert a["inexact"] == {"older": ["F"]} and a["hot"] == []
    core = [{"symbol": "A", "target": 1, "yahoo": "F"}]
    a = advisor.advise(100.0, 0.0, core, {}, {"F": history}, [], {"F": quote}, lambda c: 1.0, "EUR", SETTINGS, NOW)
    assert a["funds"]["A"]["last"] == D(0)   # the score still sees every close


def test_a_split_step_inside_a_funds_history_is_a_data_fault_one_day_later():
    """Observed: day 1 the 55 -> 11 quote was caught; day 2 the refreshed history held the raw step and the reply
    was "score 0.996, hot -80%, buy 4", and with two core funds the safe fund took the whole core."""
    prices = to(wave(), 55.0)
    history = {"A.DE": dated(prices[:-1] + [11.0]), "B.X": dated(to(wave(), 20.0))}
    quotes = {"A.DE": _quote(11.1, "EUR"), "B.X": _quote(20.0, "EUR")}
    core = [{"symbol": "A", "target": 60, "yahoo": "A.DE", "safe": True}, {"symbol": "B", "target": 30, "yahoo": "B.X"}]
    quotes["A.DE"].update(session=D(1), previous_session=D(0))
    a = advisor.advise(500.0, 0.0, core, {}, history, [], quotes, lambda c: 1.0, "EUR", SETTINGS, NOW + DAY)
    assert a["funds"]["A"]["score"] is None and a["split"]["rule"] != "safe" and a["hot"] == []
    assert a["inexact"].get("step") == ["A.DE"] and any("one-day step of more than 25%" in g for g in a["gaps"])


def test_the_step_guard_is_for_funds_only():
    """A single share can lose 30% in a day (results), and its later falls are what the rule looks for when
    stocks are allowed: only a FUND's 30% step is a data fault."""
    prices = _calm_then([1.0] * 60)
    prices = prices[:-60] + [p * 0.7 for p in prices[-60:]]      # a real 30% drop, 60 sessions ago
    prices[-1] *= 0.94                                           # and a sharp fall today
    quote = _quote(prices[-1], "EUR")
    a = _hot(dated(prices), {**quote, "kind": "EQUITY"}, funds_only=False)
    assert [c["symbol"] for c in a["hot"]] == ["F"] and not a["inexact"]
    a = _hot(dated(prices), {**quote, "kind": "ETF"}, funds_only=False)
    assert a["hot"] == [] and a["inexact"] == {"step": ["F"]}


# ---------------------------------------------------------------- which price a share count rests on

def _one(rows, quotes, yahoo="A.DE", fx=lambda c: 1.0 if c == "EUR" else None):
    history = {"A.DE": dated(to(wave(), 55.0))}
    core = [{"symbol": "A", "target": 1, "yahoo": yahoo}]
    return advisor.advise(500.0, 0.0, core, rows, history, [], quotes, fx, "EUR", SETTINGS, NOW)


def test_a_fresh_public_price_beats_the_statement_mark():
    """Observed: mark 50, fresh quote of the named listing 62: "9 share(s) at about 50.00 ... Left over 0.00",
    558 EUR of real cost against a 450 EUR core."""
    row = {"value_base": 1000.0, "price": 50.0, "fx": 1.0, "currency": "EUR", "source": "IBKR", "price_date": "2026-11-05",
           "price_note": "no public listing mapped", "yahoo": None, "history_symbol": None}
    a = _one({"A": row}, {"A.DE": _quote(55.0, "EUR")})
    f = a["funds"]["A"]
    assert f["price_local"] == 55.0 and f["price_source"] == "public" and a["counts"] == {"A": 8}
    assert a["left"] == pytest.approx(450 - 8 * 55.0)


def test_mark_and_public_price_far_apart_give_no_share_count():
    """Observed: row price 11, fresh quote 55: "counts {'A': 40}", 2,200 EUR against a 450 EUR core, no gap line."""
    row = {"value_base": 1000.0, "price": 11.0, "fx": 1.0, "currency": "EUR", "source": "IBKR", "yahoo": "A.DE", "history_symbol": None}
    a = _one({"A": row}, {"A.DE": _quote(55.0, "EUR")})
    assert a["counts"] == {} and a["unplaced"] == pytest.approx(450.0)
    assert any("differ by more than 25%" in g for g in a["gaps"])


def test_only_the_mark_prices_the_fund_and_says_so():
    row = {"value_base": 1000.0, "price": 50.0, "fx": 1.0, "currency": "EUR", "source": "IBKR", "price_date": "2026-11-05",
           "price_note": "no public price yet", "yahoo": "A.DE", "history_symbol": None}
    a = _one({"A": row}, {})
    f = a["funds"]["A"]
    assert (f["price_local"], f["price_source"], f["price_when"], f["price_listing"]) == (50.0, "IBKR", "2026-11-05", False)


def test_the_named_listing_is_bought_not_the_one_held():
    """Observed: config named SPYI.DE (EUR), the holding was a USD London line: "7 share(s) at about 70.00 USD on
    London Stock Exchange ... needs a conversion", and the score line said "in USD" for EUR closes."""
    row = {"value_base": 1000.0, "price": 70.0, "fx": 0.9, "currency": "USD", "source": "public", "price_at": NOW,
           "yahoo": "A.L", "history_symbol": "A.L"}
    a = _one({"A": row}, {"A.DE": _quote(55.0, "EUR")})
    f = a["funds"]["A"]
    assert (f["yahoo"], f["price_local"], f["currency"], f["series_currency"]) == ("A.DE", 55.0, "EUR", "EUR")
    # with no listing named, the held one is the fund's listing
    a = _one({"A": {**row, "yahoo": "A.DE", "history_symbol": "A.DE", "currency": "EUR", "fx": 1.0, "price": 56.0}},
             {"A.DE": {**_quote(55.0, "EUR"), "at": NOW - 600}}, yahoo=None)
    assert a["funds"]["A"]["price_local"] == 56.0   # the newer of two public prices of one listing


@pytest.mark.parametrize("bad", [0, -5.0, float("nan"), float("inf")])
def test_a_price_no_count_can_rest_on_never_reaches_the_share_loop(bad):
    """Observed: whole_shares({"A": 450}, {"A": -5}, 450) never returned, and Service.answer holds the lock; a NaN
    raised ValueError; a row price of 0 blocked the fall back to a fresh 55.00 quote."""
    assert advisor.whole_shares({"A": 450.0}, {"A": bad}, 450.0) == ({"A": 0}, 450.0)
    row = {"value_base": 1000.0, "price": bad, "fx": 1.0, "currency": "EUR", "source": "public", "yahoo": "A.DE", "history_symbol": "A.DE"}
    a = _one({"A": row}, {"A.DE": _quote(55.0, "EUR")})
    assert a["funds"]["A"]["price_local"] == 55.0 and a["counts"] == {"A": 8}


def test_a_short_core_holding_makes_drift_unknown():
    """Observed: "229.2% of your core now" and "-129.2% of your core now"."""
    history = {"A.DE": dated(to(wave(), 55.0)), "B.X": dated(to(wave(), 20.0))}
    core = [{"symbol": "A", "target": 60, "yahoo": "A.DE"}, {"symbol": "B", "target": 30, "yahoo": "B.X"}]
    rows = {"A": {"value_base": 2000.0}, "B": {"value_base": -1000.0}}
    a = advisor.advise(500.0, 0.0, core, rows, history, [], {"A.DE": _quote(55.0, "EUR"), "B.X": _quote(20.0, "EUR")},
                       lambda c: 1.0, "EUR", SETTINGS, NOW)
    assert not a["drift_known"] and a["funds"]["A"]["held"] is None and any("held short" in g for g in a["gaps"])


def test_one_fund_written_two_ways_is_checked_once():
    """Observed: core yahoo "hot.de" beside watchlist "HOT.DE": "hot: ['HOT.DE', 'hot.de'] checked 2"."""
    prices = _calm_then([0.93])
    history = dated(prices)
    core = [{"symbol": "A", "target": 1, "yahoo": "hot.de"}]
    q = _quote(prices[-1], "EUR")
    a = advisor.advise(100.0, 0.0, core, {}, {"HOT.DE": history, "hot.de": history}, ["HOT.DE"], {"HOT.DE": q, "hot.de": q},
                       lambda c: 1.0, "EUR", SETTINGS, NOW)
    assert a["checked"] == 1 and len(a["hot"]) == 1
    assert svc.clean_config({"advisor_core": [{"symbol": "A", "target": 1, "yahoo": "hot.de"}]})["advisor_core"][0]["yahoo"] == "HOT.DE"


def test_amounts_are_whole_cents_before_anything_is_split():
    """Observed: "opportunity slice -0.00 EUR" and "+ 0.00 EUR carried over" from sub-cent inputs."""
    a = advisor.advise(100.004, 0.0, [], {}, {}, [], {}, lambda c: 1.0, "EUR", {**SETTINGS, "opportunity": 0.0}, NOW, carry=0.004)
    assert (a["amount"], a["carry"]) == (100.0, 0.0) and math.copysign(1, a["slice_money"]) == 1 and math.copysign(1, a["pot"]) == 1


# ---------------------------------------------------------------- the reply's words

def test_the_buy_line_says_where_its_price_is_from_and_how_old(adv):
    service, _, _, _ = adv
    _, text = service.answer("advise", amount=500.0)
    buys = [l for l in text.splitlines() if l.startswith("- Buy ")]
    assert len(buys) == 2 and all("[public price, delayed, of 2026-11-06 15:00 UTC]" in l for l in buys)


def test_a_small_sum_that_moves_waiting_cash_into_the_core_says_so(adv):
    """Observed: 100 EUR with 150 EUR waiting: cap 30, 130 EUR of the reserve bought core shares, with no word
    that the smaller sum was why. The cap is the operator's rule and stays; the reply now names what it moved."""
    service, _, home, config = adv
    _set(home, config, watchlist=["CALM"])
    _, text = service.answer("advise", amount=100.0, reserve=150.0)
    assert "may wait up to 30.00 EUR (3 slices); the 130.00 EUR above that joins the core now" in text
    assert "Note: 120.00 EUR of that is cash you were already holding for an opportunity" in text
    assert "ask again with at most 20.00 EUR as opportunity cash" in text
    _, text = service.answer("advise", amount=500.0, reserve=150.0)   # the usual month: only the new slice overflows
    assert "above that joins the core now" in text and "Note: " not in text


@pytest.mark.parametrize("changes", [{"opportunity_pct": 0}, {"opportunity_cap_slices": 0}])
def test_a_switched_off_slice_keeps_nothing_and_suggests_no_hot_buy(adv, changes):
    """Observed: "keep the opportunity money (0.00 EUR) as cash: one share of each hot fund costs more than that"
    followed by "Before buying, find out WHY it fell"; and "(... up to 0.00 EUR)"."""
    service, _, home, config = adv
    _set(home, config, **changes)
    _, text = service.answer("advise", amount=500.0, reserve=40.0)
    assert "switched off" in text and "joins the core now" in text and text.splitlines()[1].startswith("Core 540.00 EUR")
    assert "No opportunity money this time" in text and "Falling unusually hard now, for interest only: CHIPX" in text
    assert "find out WHY" not in text and "Suggested: keep the opportunity money" not in text and "Hot now" not in text
    assert "NEXT TIME: say the new sum, plus" in text and "0.00 EUR of opportunity cash" in text and "-0.00" not in text


def test_no_reserve_means_no_cash_you_said_you_hold(adv):
    service, _, home, config = adv
    _set(home, config, watchlist=["CALM"])
    _, text = service.answer("advise", amount=500.0)
    assert "50.00 EUR in total (this slice)." in text and "you said you hold" not in text
    _, text = service.answer("advise", amount=500.0, reserve=20.0)
    assert "70.00 EUR in total (this slice and the cash you said you hold)." in text


def test_percentages_are_not_rounded_into_other_numbers(adv):
    """Observed: opportunity_pct 12.5 printed "Core 437.50 EUR (88% ...), opportunity slice 62.50 EUR (12%)"."""
    service, _, home, config = adv
    _set(home, config, opportunity_pct=12.5)
    _, text = service.answer("advise", amount=500.0)
    assert "Core 437.50 EUR (87.5%), opportunity slice 62.50 EUR (12.5%)" in text


def test_kept_and_core_are_one_holding_once(adv):
    """Observed: "Kept, not bought any more: WRLD (WORLD ETF), 100.0% of your holdings." above "- Buy WRLD: 8
    share(s)"; and ticker + ISIN + lower case in advisor_kept printed the fund three times, "300.0%"."""
    service, _, home, config = adv
    _set(home, config, advisor_kept=["WRLD", "wrld"])
    _, text = service.answer("advise", amount=500.0)
    assert "Kept, not bought" not in text and "- Buy WRLD: " in text
    assert text.count("Check: WRLD is in both advisor_core and advisor_kept") == 1
    _set(home, config, advisor_kept=["ACME", "acme", "US0000000001"])
    _, text = service.answer("advise", amount=500.0)
    line = next(l for l in text.splitlines() if l.startswith("Kept, not bought"))
    assert line.count("ACME") == 2 and "300" not in line   # the ticker and IBKR's name for it, once


def test_one_holding_named_twice_in_the_core_gives_no_split(adv):
    """Observed: ticker and ISIN of one fund as two core funds: each "50.0% of your core now", and two buy lines."""
    service, web, home, config = adv
    statement = STATEMENT.replace('symbol="WRLD" description="WORLD ETF" conid="2"', 'symbol="WRLD" description="WORLD ETF" conid="2" isin="IE00WRLD0001"')
    assert statement != STATEMENT
    web.statement = statement
    service.refresh_flex(service.config())
    _set(home, config, advisor_core=[{"symbol": "WRLD", "target": 50}, {"symbol": "IE00WRLD0001", "target": 50}])
    _, text = service.answer("advise", amount=500.0)
    assert "names one holding twice (WRLD and IE00WRLD0001" in text and "Give no split" in text and "Buy" not in text


def test_a_single_share_as_a_core_fund_is_flagged_and_is_no_fund_candidate(adv):
    """Observed: ACME (EQUITY) as core was counted in "2 funds with usable prices" and listed under "Closest to
    the rule" right after "Funds only: single stocks are not candidates"."""
    service, web, home, config = adv
    web.kinds["ACME"] = "EQUITY"
    _set(home, config, advisor_core=[{"symbol": "ACME", "target": 1}], watchlist=["CALM"])
    service.tick()
    service.refresh_prices(service.config())
    service.refresh_watch(service.config())
    _, text = service.answer("advise", amount=500.0)
    assert "Check: core fund ACME is listed as one company's share (equity), not a fund" in text
    assert "Left out as not a fund (or type unknown): ACME" in text
    assert not any(l.startswith("- ACME") and " times its usual move" in l for l in text.splitlines())


def test_the_cash_check_runs_when_the_statement_has_no_positions_section(adv):
    """Observed: cash known (500 on the statement), holdings unknown, 434 EUR... of buys above it: no "Check:"."""
    service, web, home, config = adv
    start, end = STATEMENT.index("<OpenPositions>"), STATEMENT.index("</OpenPositions>") + len("</OpenPositions>")
    web.statement = STATEMENT[:start] + STATEMENT[end:]
    service.refresh_flex(service.config())
    assert service.state["flex"].get("positions_known") is False
    _set(home, config, advisor_core=[{"symbol": "EMRG", "target": 1, "yahoo": "EMRG.DE"}])
    _, text = service.answer("advise", amount=5000.0)
    assert "more than the cash on IBKR's statement" in text and "(500.00 EUR)" in text


def test_a_stale_statement_is_said_on_the_holdings_line_not_only_at_the_bottom(adv):
    service, _, _, _ = adv
    _, text = service.answer("advise", amount=500.0)
    assert "statement of 2026-11-05: buys after it" in text
    service.clock = lambda: NOW + 6 * DAY
    _, text = service.answer("advise", amount=500.0)
    assert "statement of 2026-11-05 (STALE: several days old or undated, so they may have changed): buys" in text


def test_a_symbol_that_never_had_a_price_is_named_and_does_not_hold_the_stale_label_on(adv):
    """Observed: one mistyped symbol made "(STALE: an older price is used ...)" permanent: "10 of 11", with ten
    prices fresh and the eleventh never there."""
    service, _, home, config = adv
    _set(home, config, watchlist=["CHIPX", "CALM", "TYPO.DE"])
    service.refresh_watch(service.config())
    _, text = service.answer("advise", amount=500.0)
    line = next(l for l in text.splitlines() if l.startswith("Watchlist prices fetched"))
    assert "4 of 4;" in line and "STALE" not in line
    assert "No price has ever arrived for: TYPO.DE. If that lasts, the symbol is mistyped or no longer listed." in text


def test_a_doubtful_series_is_named_with_its_reason(adv):
    service, _, _, _ = adv
    service.state["watch_quotes"]["CHIPX"]["previous_session"] = "2026-11-03"
    _, text = service.answer("advise", amount=500.0)
    assert "Hot now" in text and "Hot now: 1" not in text
    assert ("Not checked for a hot fall this time, its price history does not line up with the session before its latest "
            "price: CHIPX. Checked again when that clears.") in text


def test_a_short_history_is_not_called_five_years(adv):
    service, _, _, _ = adv
    _, text = service.answer("advise", amount=500.0)   # the fixture's histories are 700 days
    assert "Prices up to 2026-11-06, in EUR on Xetra; only 2.8 years of history, not 5." in text


# ---------------------------------------------------------------- the refresh rounds

@pytest.fixture
def ticking(tmp_path):
    web = FakeWeb()
    web.prices.update({"EMRG.DE": (20.0, "EUR"), "CALM": (50.0, "USD")})
    web.kinds.update({"CALM": "ETF", "EMRG.DE": "ETF", "WRLD.DE": "ETF"})
    web.history = {"WRLD.DE": to(wave(), 55.0), "EMRG.DE": to(wave(), 20.0), "CALM": to(wave(), 50.0), "ACME": to(wave(), 110.0), "VT": to(wave(), 100.0)}
    token = tmp_path / "token"
    token.write_text("T\n")
    home = tmp_path / "home"
    home.mkdir()
    config = {"flex_query_id": "4242", "advisor_core": CORE, "watchlist": ["CALM"]}
    (home / "config.json").write_text(json.dumps(config))
    clock = {"now": NOW}
    service = svc.Service(home, token, get=web, clock=lambda: clock["now"], sleep=lambda _s: None)
    service.tick()
    return service, web, clock, home, config


def _quote_calls(web, name=None):
    return [u for u, p in web.calls if "yahoo" in u and p.get("range") == "5d" and (name is None or u.endswith("/" + name))]


def _run(service, clock, hours, step=30):
    for _ in range(int(hours * 3600 / step)):
        clock["now"] += step
        service.tick()


def test_a_symbol_that_never_answers_does_not_run_the_round_every_five_minutes(ticking):
    """Observed: one mistyped watchlist symbol: 822 chart requests in 6 hours against 144, every symbol 72 times."""
    service, web, clock, home, config = ticking
    _set(home, config, watchlist=["CALM", "TYPO.DE"])
    before = len(_quote_calls(web, "CALM"))
    _run(service, clock, 6)
    assert len(_quote_calls(web, "TYPO.DE")) <= 13            # tried once soon, then with the half-hour round
    assert 11 <= len(_quote_calls(web, "CALM")) - before <= 13


def test_a_new_symbol_is_still_tried_within_minutes_once(ticking):
    service, web, clock, home, config = ticking
    _run(service, clock, 0.1)                                   # the round has just run
    web.prices["NEW.DE"] = (10.0, "EUR")
    _set(home, config, watchlist=["CALM", "NEW.DE"])
    _run(service, clock, 0.1)
    assert "NEW.DE" in service.state["watch_quotes"]


def test_a_429_pauses_the_price_and_watch_rounds_for_an_hour(ticking):
    """Observed: under 429 the watch round retried every 300 s while a symbol was missing, and the price round
    carried on every 15 minutes."""
    service, web, clock, home, config = ticking
    limited = {"on": True}
    real = service.get

    def get(url, params):
        if "yahoo" in url and limited["on"]:
            web.calls.append((url, dict(params)))
            raise market.RateLimited("HTTP 429")
        return real(url, params)
    service.get = get
    clock["now"] += 31 * 60
    before = len([u for u, _ in web.calls if "yahoo" in u])
    _run(service, clock, 0.9)
    assert len([u for u, _ in web.calls if "yahoo" in u]) - before <= 3    # one per round kind, then quiet
    limited["on"] = False
    _run(service, clock, 0.5)
    assert service.state["watch_quotes"]["CALM"]["fetched"] > NOW + 3600


def test_a_symbol_taken_off_the_watchlist_is_forgotten(ticking):
    """Observed: a removed symbol stayed in watch_quotes, and its currency's rate was fetched every round."""
    service, web, clock, home, config = ticking
    assert "CALM" in service.state["watch_quotes"]
    _set(home, config, watchlist=[])
    _run(service, clock, 1)
    assert "CALM" not in service.state["watch_quotes"] and "CALM" not in service.state["watch_tried"]


def test_a_history_whose_last_bar_was_live_is_fetched_again_once_that_session_is_over(ticking):
    """Observed: the history is refetched every 20 hours at whatever time that falls, so yesterday's stored bar
    was a mid-session price until the next refresh."""
    service, web, clock, home, config = ticking
    assert service.state["history_live"]["CALM"] == {"live": "2026-11-06", "fetched": "2026-11-06", "offset": 0}
    count = lambda: len([u for u, p in web.calls if u.endswith("/CALM") and p.get("range") == "5y"])  # noqa: E731
    before = count()
    _run(service, clock, 8.9)        # 23:54 UTC the same day
    assert count() == before
    _run(service, clock, 0.2)        # past midnight: that session is over
    assert count() == before + 1 and service.state["history_live"]["CALM"]["fetched"] == "2026-11-07"
    assert service.state["history_live"]["CALM"]["live"] is None   # the fake's last bar is still the 6th: a close now


def test_early_history_fetches_are_bounded(ticking):
    """A history Yahoo keeps serving short of the previous session must not be asked for every hour."""
    service, web, clock, home, config = ticking
    count = lambda: len([u for u, p in web.calls if u.endswith("/CALM") and p.get("range") == "5y"])  # noqa: E731
    _run(service, clock, 9.2)        # the one fetch after midnight
    base = count()
    service.state["watch_quotes"]["CALM"]["previous_session"] = "2026-11-09"   # the history can never reach it
    service.state["watch_quotes"]["CALM"]["session"] = "2026-11-10"
    service.refresh_watch = lambda cfg: None
    _run(service, clock, 9)
    assert count() - base == svc.HISTORY_EARLY_MAX - 1   # the midnight one was early too: three per 20 hours in all


def test_a_history_stored_by_the_old_version_is_fetched_again(ticking):
    service, web, clock, home, config = ticking
    count = lambda: len([u for u, p in web.calls if p.get("range") == "5y"])  # noqa: E731
    service.state["history_live"] = {}
    clock["now"] += 3700
    before = count()
    service.tick()
    assert count() - before == len(service.histories) and len(service.state["history_live"]) == len(service.histories)


def test_the_quote_carries_its_previous_session_and_event_days():
    closes = (90.0, 95.0, 100.0)
    body = json.loads(_chart(100.0, "EUR", closes=closes))
    stamp = body["chart"]["result"][0]["timestamp"][1]
    body["chart"]["result"][0]["events"] = {"dividends": {str(stamp): {"amount": 0.5, "date": stamp}},
                                            "splits": {"1": {"date": stamp - DAY, "numerator": 5}}, "odd": 1}
    quote = market.fetch_chart("F", lambda url, params: json.dumps(body), json.loads)
    assert quote["previous_session"] == "2026-11-05" and quote["previous_close"] == 95.0
    assert quote["events"] == ["2026-11-04", "2026-11-05"]
    plain = market.fetch_chart("F", lambda url, params: _chart(100.0, "EUR", closes=(100.0,)), json.loads)
    assert plain["previous_session"] is None and plain["events"] == []


# ---------------------------------------------------------------- config and HTTP

@pytest.mark.parametrize("raw,name", [({"benchmark": "../../x"}, "benchmark"), ({"benchmark": ""}, "benchmark"),
                                      ({"symbol_overrides": {"ACME": "a/b"}}, "symbol_overrides")])
def test_a_yahoo_symbol_setting_must_be_a_symbol(raw, name):
    """A symbol goes into the chart URL and a history file name."""
    cleaned = svc.clean_config(raw)
    assert name in cleaned["rejected"] and cleaned["benchmark"] == "VT" and cleaned["symbol_overrides"] == {}
    assert svc.clean_config({"benchmark": "ACWI", "symbol_overrides": {"ACME": "ACME.DE"}})["rejected"] == []


def test_a_bad_entry_in_the_state_file_does_not_fail_every_view(adv):
    service, _, home, _ = adv
    state = json.loads((home / "state.json").read_text())
    state["watch_quotes"]["CALM"] = "oops"
    state["history_live"] = ["x"]
    (home / "state.json").write_text(json.dumps(state))
    again = svc.Service(home, service.token_file, get=service.get, clock=lambda: NOW, sleep=lambda _s: None)
    ok, text = again.answer("advise", amount=500.0)
    assert ok and "CALM" not in again.state["watch_quotes"] and again.state["history_live"] == {}


@pytest.fixture
def http(adv):
    service, *_ = adv
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), svc.make_handler(service, "the-key"))
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()  # shutdown() waits a poll (0.5 s default)
    import urllib.request

    def ask(query):
        request = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/advise?{query}", headers={"X-Ibkr-Service-Key": "the-key"})
        return json.loads(urllib.request.urlopen(request, timeout=10).read())
    yield ask
    httpd.shutdown()


@pytest.mark.parametrize("query", [
    "amount=500_000", "amount=5_0_0", "amount=1e3", "amount=%D9%A5%D9%A0%D9%A0", "amount=+500", "amount=%20500", "amount=500.",
    "amount=.5", "amount=500&amount=900", "amount=500&carry=" + "0" * 24 + "12.40", "amount=500&carry=0.0000000000000000000001e22",
    "amount=500&reserve=1_0", "amount=1234567890123"])
def test_http_numbers_are_plain_digits_given_once(http, query):
    """Observed: "500_000" gave advice for 500,000.00 EUR; a carry cut at 24 characters became 0 or another number;
    of two amounts the first won silently."""
    body = http(query)
    assert body["ok"] is False and "must be a number" in body["text"]


@pytest.mark.parametrize("query,head", [("amount=500", "for 500.00 EUR"), ("amount=500.50&reserve=0&carry=12.4", "for 500.50 EUR"),
                                        ("amount=0.01", "for 0.01 EUR"), ("amount=10000000", "for 10,000,000.00 EUR")])
def test_http_plain_numbers_pass(http, query, head):
    body = http(query)
    assert body["ok"] is True and head in body["text"].splitlines()[0]


# ---------------------------------------------------------------- the agent's tool

@pytest.mark.parametrize("name", ["amount", "reserve", "carry"])
@pytest.mark.parametrize("text", ["500 EUR 50", "500€ 50€", "500, 50", "500 600", "37.125", "12.345", "12 EUR 34", "5€0",
                                  "1 2 3", "1 eur 500", "1e3", "1_000", "+500", "500.", ".5", "1.5k"])
async def test_a_string_that_could_be_two_numbers_or_two_readings_is_refused(adv_tool, name, text):
    """Observed: amount "500 EUR 50" -> advice for 50,050.00 EUR; carry "37.125" -> "37,125.00 EUR carried over"."""
    from ghost_agent.tools.portfolio import tool_portfolio
    args = {"amount": 500, name: text}
    result = await tool_portfolio(action="advise", **args)
    assert result.startswith(f"Error: portfolio '{name}' must be one plain number"), result[:160]
    assert "ask them which they mean" in result and "convert" not in result


@pytest.mark.parametrize("text", ["$500", "500 USD", "£50", "500 dollars", "500 CAD", "¥9000"])
async def test_another_currency_is_refused_without_telling_the_model_to_convert(adv_tool, text):
    """Observed: "convert a sum in another currency first" beside "never compute your own": the agent has no
    exchange rate, so the likely recovery was a rate from memory and a bare number."""
    from ghost_agent.tools.portfolio import tool_portfolio
    for name in ("amount", "reserve", "carry"):
        result = await tool_portfolio(action="advise", **{"amount": 500, name: text})
        assert result.startswith(f"Error: portfolio '{name}' looks like a sum in another currency"), result[:120]
        assert "Don't convert it yourself: ask the owner" in result


@pytest.mark.parametrize("kwargs,head,sent", [
    ({"amount": 500, "carry": 37.12}, "500.00", "37.12"), ({"amount": 500, "carry": "37,12"}, "500.00", "37.12"),
    ({"amount": "1'500"}, "1,500.00", None), ({"amount": "1 500,50 €"}, "1,500.50", None), ({"amount": "1\u00a0500\u00a0000"}, "1,500,000.00", None),
    ({"amount": 500, "reserve": 0, "carry": False}, "500.00", None), ({"amount": 500, "reserve": "0", "carry": " "}, "500.00", None),
    ({"amount": 0.1 + 0.2}, "0.30", None), ({"amount": 10_000_000}, "10,000,000.00", None)])
async def test_plain_numbers_still_pass(adv_tool, kwargs, head, sent):
    from ghost_agent.tools.portfolio import tool_portfolio
    result = await tool_portfolio(action="advise", **kwargs)
    assert result.startswith(f"PORTFOLIO ADVICE for {head} EUR")
    assert (f"{sent} EUR carried over" in result) if sent else ("carried over from last time" not in result)


@pytest.mark.parametrize("value", [37.125, 1.5001, 0.005, "1,500", "37,125", "1,500,50", "EUR 500 EUR", "0,004", "1 500",
                                   10_000_000.01, 1e8, b"500", [500], {"a": 1}, "5" + " " * 200 + "x"])
async def test_a_number_money_cannot_be_is_refused_whatever_its_type(adv_tool, value):
    """Second review: the NUMBER 37.125 (the owner's "37.125", unquoted by the model) was rounded to 37.12 while the
    string was refused; "37,125" was read as 37,125; a marker at both ends, a decimal mark equal to the group mark
    and a grouped number starting with 0 were read; the limit and the type were unpinned."""
    from ghost_agent.tools.portfolio import tool_portfolio
    for name in ("amount", "reserve", "carry"):
        result = await tool_portfolio(action="advise", **{"amount": 500, name: value})
        assert result.startswith(f"Error: portfolio '{name}' must be one plain number"), (name, result[:120])
    assert "at most two decimals" in result and "1.500 or 1,500" in result


def test_a_long_string_is_not_read_at_all():
    """Second review: "500" + 100,000 spaces + "x" took a minute in the marker pattern, on the event loop."""
    import time
    from ghost_agent.tools.portfolio import MAX_NUMBER_TEXT, _number
    started = time.time()
    assert _number("500" + " " * 200_000 + "x", 0.0) is None and _number("5" * (MAX_NUMBER_TEXT + 1), 0.0) is None
    assert time.time() - started < 1.0 and _number("1'000'000.50 euros", 0.0) == 1000000.5


async def test_advise_needs_an_amount_above_zero(adv_tool):
    from ghost_agent.tools.portfolio import tool_portfolio
    for amount in (0, "0", 0.0, None, "", " "):
        result = await tool_portfolio(action="advise", amount=amount, carry=20)
        assert result.startswith("Error: portfolio 'amount' must be one plain number above 0"), result[:100]


async def test_advise_numbers_on_another_action_are_an_error_not_a_dropped_sum(adv_tool):
    """Observed: {amount: 500} with no action answered with a summary; action=review, amount=500 gave a review."""
    from ghost_agent.tools.portfolio import tool_portfolio
    for kwargs in ({"amount": 500}, {"action": "review", "amount": 500}, {"action": "summary", "reserve": "junk"},
                   {"action": "health", "carry": float("nan")}):
        result = await tool_portfolio(**kwargs)
        assert result.startswith("Error: portfolio action ") and "those belong to action 'advise'" in result
    assert (await tool_portfolio(action="review", amount=5, carry=7)).startswith("Error: portfolio action 'review' takes no amount / carry:")
    # a model that fills every argument with an empty default is not refused (second review: "0", " ", [] were)
    for empty in (0, 0.0, "0", "0.00", "0,0", "", " ", None, False, [], {}):
        assert (await tool_portfolio(action="summary", amount=empty, reserve=empty, carry=empty)).startswith("PORTFOLIO"), empty


async def test_a_symbol_with_advise_is_said_to_be_ignored_and_never_fails_the_call(adv_tool):
    """Observed: symbol="SPYI:XETRA" with advise: "that doesn't look like a ticker symbol", for an argument advise
    never uses; symbol="VWCE": generic advice with no word."""
    from ghost_agent.tools.portfolio import tool_portfolio
    for symbol in ("VWCE", "SPYI:XETRA", "the world fund"):
        result = await tool_portfolio(action="advise", amount=500, symbol=symbol)
        assert result.startswith("PORTFOLIO ADVICE for 500.00 EUR") and result.endswith("not by a symbol.)")
    assert "symbol was ignored" not in await tool_portfolio(action="advise", amount=500)
    assert (await tool_portfolio(action="position", symbol="SPYI:XETRA")) == "Error: that doesn't look like a ticker symbol."


def test_huge_numbers_are_refused_not_raised():
    from ghost_agent.tools.portfolio import _number
    assert _number(10 ** 400, 0.01) is None and _number("9" * 400, 0.01) is None


@pytest.mark.parametrize("data", [b"\xff\xfe\x00k", "﻿secretkey".encode(), "clé".encode(), b"two words", b"a\x00b", b"a\x07b", b"k" * 5000])
def test_a_key_file_that_is_not_a_plain_key_means_not_configured(tmp_path, monkeypatch, data):
    """Observed: a non-UTF-8 key file raised UnicodeDecodeError out of portfolio_configured(), which the tool list
    of every request calls; a key with a byte-order mark made every call raise UnicodeEncodeError."""
    import asyncio
    from ghost_agent.tools import portfolio as tool
    key = tmp_path / "key"
    key.write_bytes(data)
    monkeypatch.setenv("GHOST_PORTFOLIO_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("GHOST_PORTFOLIO_KEY_FILE", str(key))
    assert tool.portfolio_configured() is False
    assert asyncio.run(tool.tool_portfolio(action="status")) == "Error: the portfolio service isn't configured on this agent."
    key.write_bytes(b"  good-KEY_123\n")
    assert tool.portfolio_configured() is True


async def _served(monkeypatch, tmp_path, body, status=200):
    from http.server import BaseHTTPRequestHandler

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            payload = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()  # shutdown() waits a poll (0.5 s default)
    key = tmp_path / "key"
    key.write_text("k\n")
    monkeypatch.setenv("GHOST_PORTFOLIO_URL", f"http://127.0.0.1:{httpd.server_address[1]}")
    monkeypatch.setenv("GHOST_PORTFOLIO_KEY_FILE", str(key))
    from ghost_agent.tools.portfolio import tool_portfolio
    try:
        return await tool_portfolio(action="status")
    finally:
        httpd.shutdown()


@pytest.mark.parametrize("body", [{"ok": True, "text": None}, {"ok": True, "text": ""}, {"ok": True, "text": "  "},
                                  {"ok": True, "text": {"a": 1}}, {"ok": True}, b"<html>", [1]])
async def test_an_answer_without_text_is_unreadable_not_a_success(monkeypatch, tmp_path, body):
    """Observed: ok true with text null returned the word "None"; with "" an empty success."""
    assert (await _served(monkeypatch, tmp_path, body)) == "Error: the portfolio service sent an unreadable answer (HTTP 200)."


async def test_answers_map_to_plain_errors_and_a_runaway_text_is_cut(monkeypatch, tmp_path):
    from ghost_agent.tools import portfolio as tool
    assert (await _served(monkeypatch, tmp_path, {"ok": False, "text": "unauthorized"}, 401)) == "Error: the portfolio service refused this agent's key."
    assert (await _served(monkeypatch, tmp_path, {"ok": False, "text": "no statement yet"})) == "Error: no statement yet"
    assert (await _served(monkeypatch, tmp_path, {"ok": True, "text": "fine"}, 500)) == "Error: fine"
    long = await _served(monkeypatch, tmp_path, {"ok": True, "text": "x" * (tool.MAX_TEXT + 500)})
    assert long.startswith("x" * tool.MAX_TEXT + "\n[cut here") and len(long) < tool.MAX_TEXT + 100
    assert (await _served(monkeypatch, tmp_path, {"ok": True, "text": "x" * tool.MAX_TEXT})) == "x" * tool.MAX_TEXT


async def test_a_malformed_url_setting_is_an_error_not_a_raise(monkeypatch, tmp_path):
    """Observed: a port of 99999 raised OverflowError out of the call."""
    from ghost_agent.tools.portfolio import tool_portfolio
    key = tmp_path / "key"
    key.write_text("k\n")
    monkeypatch.setenv("GHOST_PORTFOLIO_KEY_FILE", str(key))
    for url in ("http://127.0.0.1:99999", "http://[::1", "http://127.0.0.1:1"):
        monkeypatch.setenv("GHOST_PORTFOLIO_URL", url)
        result = await tool_portfolio(action="status")
        # §4XC r3: a URL with no trusted host is refused before any client is built (the key
        # check runs for every URL); either way it is an error string, never a raise.
        assert result.startswith(("Error: the portfolio service didn't answer (",
                                  "Error: the portfolio service isn't reachable safely")), result


async def test_a_proxy_in_the_environment_never_carries_the_key(adv_tool, monkeypatch):
    """httpx reads ALL_PROXY when no proxy is given: the key would go to whatever that names."""
    from ghost_agent.tools.portfolio import tool_portfolio
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    assert (await tool_portfolio(action="status")).startswith("PORTFOLIO SERVICE")


def test_the_tool_tells_the_model_what_amount_is():
    from ghost_agent.tools.portfolio import PORTFOLIO_TOOL_DEFINITION as definition
    text = definition["function"]["description"]
    assert "amount is the NEW money only: never add the carry or the opportunity cash into it" in text
    assert "never convert a currency yourself" in text and "don't call 'advise': ask the owner first" in text
    assert "1.500 or 1,500" in text and "Call 'advise' once for a given sum, opportunity cash and carry" in text


# ---------------------------------------------------------------- the figures reach a build, whole

@pytest.fixture
def store(tmp_path):
    from ghost_agent.memory.projects import ProjectStore
    return ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")


async def test_a_task_turn_gets_the_data_its_request_fetched(monkeypatch, store):
    """Observed: `render_block` had no caller since the spec executor was removed (§4UY), so a build inside the
    owner's request no longer saw the portfolio figures (request 298833ef: a dashboard seeded with invented prices).
    Driven through the real advance: the prompt the task turn is started with is read."""
    from ghost_agent.core import request_data as rd
    from ghost_agent.utils.logging import request_id_context
    from tests.test_4ul_autopilot_turns import _advance, _ctx, _project
    from tests.test_4ul_review2 import _turn
    monkeypatch.setenv("GHOST_PROJECT_TASK_TURNS", "1")
    rd._reset_for_tests()
    pid, tid = _project(store, "Build the dashboard → app.py")
    seen = []

    async def go(agent, kw):
        return "looked at it"
    _turn(monkeypatch, store, go, seen)
    token = request_id_context.set("req-owner-1")
    try:
        rd.note_result("portfolio", {"action": "summary"}, "PORTFOLIO\nWRLD: 20 x 55.00 EUR", ok=True)
        rd.note_result("portfolio", {"action": "summary"}, "another request's figures 77.77", ok=True, req_id="req-other")
        await _advance(_ctx(store), pid, owner=True)
    finally:
        request_id_context.reset(token)
    prompt = seen[0]["prompt"]
    assert "PROJECT TASK" in prompt and "DATA THIS REQUEST FETCHED" in prompt
    assert "WRLD: 20 x 55.00 EUR" in prompt and "Use these EXACT values" in prompt and "77.77" not in prompt
    # a turn outside any request (idle autopilot) gets the task alone, though that data is still held
    assert "WRLD: 20 x 55.00 EUR" in rd.render_block("req-owner-1")
    pid2, _ = _project(store, "Build another → b.py")
    await _advance(_ctx(store), pid2, owner=False)
    assert "DATA THIS REQUEST FETCHED" not in seen[-1]["prompt"] and "PROJECT TASK" in seen[-1]["prompt"]
    # an unattended batch that IS a request (a scheduled one) gets its own request's data
    pid3, _ = _project(store, "Build a third → c.py")
    token = request_id_context.set("req-owner-1")
    try:
        await _advance(_ctx(store), pid3, owner=False)
    finally:
        request_id_context.reset(token)
    assert "WRLD: 20 x 55.00 EUR" in seen[-1]["prompt"]
    rd._reset_for_tests()


def test_an_advise_reply_is_kept_whole_for_a_build(adv):
    """Observed: the 4,000-character head cut dropped the reply's last lines (statement date, STALE, data gaps)."""
    from ghost_agent.core import request_data as rd
    service, _, home, config = adv
    service.clock = lambda: NOW + 6 * DAY
    _, text = service.answer("advise", amount=500.0, reserve=100.0, carry=20.0)
    assert 3500 < len(text) < rd.RESULT_MAX_CHARS and text.splitlines()[-1].startswith("Data gap")
    rd._reset_for_tests()
    assert rd.note_result("portfolio", {"action": "advise"}, text, ok=True, req_id="r1")
    assert text in rd.render_block("r1") and "cut here" not in rd.render_block("r1")
    longest = text + "\n" + "- one more hot or near line of the usual length " * 40      # the longest replies: several hot funds
    assert 5500 < len(longest) < rd.RESULT_MAX_CHARS and rd.note_result("portfolio", {"action": "advise"}, longest, ok=True, req_id="r2")
    assert longest.strip() in rd.render_block("r2")
    rd._reset_for_tests()


def test_a_portfolio_result_is_never_thinned_in_a_long_turn(adv):
    """Observed (by reading): above 60% context use an older tool row keeps its first and last three lines plus
    lines with error/fail/warning/result/total/summary: the buy lines, "Check:" and "NEXT TIME" hold none of them."""
    from ghost_agent.core.context_manager import ContextManager
    service, _, _, _ = adv
    _, text = service.answer("advise", amount=500.0)
    manager = ContextManager.__new__(ContextManager)
    manager._summaries_cache = __import__("collections").OrderedDict()
    manager._summaries_cache_max = 8
    manager._keep_outcome = lambda msg, summary: {**msg, "content": summary}
    kept = manager._summarize_tool_output({"role": "tool", "name": "portfolio", "content": text})
    assert kept["content"] == text and "NEXT TIME" in kept["content"]
    other = manager._summarize_tool_output({"role": "tool", "name": "execute", "content": text})
    assert "lines compressed]" in other["content"] and "NEXT TIME" not in other["content"]   # the control: others are


# ---------------------------------------------------------------- the rule's own arithmetic (review: 19 hand mutants survived)

def _path(n=600, seed=7):
    """A fixed, uneven price path: a slow climb, a wiggle of changing size, a dip and a late high."""
    out, p = [], 100.0
    for t in range(n):
        p *= 1 + 0.0003 + 0.012 * math.sin(t * 0.9 + seed) * (1.5 if 200 < t < 260 else 0.6) - (0.004 if 400 < t < 430 else 0)
        out.append(p)
    return out


def test_the_hot_measures_are_the_ones_the_reply_names():
    """Each figure against a plain recomputation: the usual move is the past YEAR's daily spread times the square
    root of the days; the fall is from the 52-WEEK high; the worst span is the most unusual of 1, 5 and 21 days."""
    prices = _path()
    prices[150] *= 3                      # an old spike: an all-time high, and noise outside the past year
    prices[-1] *= 0.95
    s = advisor.hot_signal(prices)
    year = prices[-253:]
    returns = [b / a - 1 for a, b in zip(year, year[1:])]
    mean = sum(returns) / len(returns)
    sigma = math.sqrt(sum((r - mean) ** 2 for r in returns) / len(returns))
    assert s["volatility"] == pytest.approx(sigma * math.sqrt(252))
    for move, days in zip(s["moves"], (1, 5, 21)):
        change = prices[-1] / prices[-1 - days] - 1
        assert move["change"] == pytest.approx(change) and move["z"] == pytest.approx(change / (sigma * math.sqrt(days)))
    assert s["fall"] == pytest.approx(prices[-1] / max(prices[-252:]) - 1) and s["fall"] > prices[-1] / max(prices) - 1 + 0.1
    assert s["worst"] is min(s["moves"], key=lambda m: m["z"])
    assert advisor.hot_signal(prices[-(advisor.MIN_HOT_DAYS - 1):]) is None and advisor.hot_signal(prices[-advisor.MIN_HOT_DAYS:])
    assert advisor.MIN_HOT_DAYS == 252 + 21 + 1


def test_the_cheapness_measures_are_the_ones_the_reply_names():
    prices = _path(700)
    c = advisor.cheapness(prices)
    falls = [prices[t] / max(prices[t - 251:t + 1]) - 1 for t in range(251, 700)]
    gaps = [prices[t] / (sum(prices[t - 199:t + 1]) / 200) - 1 for t in range(251, 700)]
    months = [prices[t] / prices[t - 21] - 1 for t in range(251, 700)]
    rank = lambda xs: sum(1 for x in xs if x <= xs[-1]) / len(xs)  # noqa: E731
    assert (c["fall"], c["gap"], c["month"]) == pytest.approx((falls[-1], gaps[-1], months[-1]))
    assert c["ranks"] == pytest.approx({"fall": rank(falls), "gap": rank(gaps), "month": rank(months)})
    assert c["score"] == pytest.approx(1 - (rank(falls) + rank(gaps) + rank(months)) / 3)
    assert len({round(rank(falls), 3), round(rank(gaps), 3), round(rank(months), 3)}) == 3   # three different measures


def test_the_split_strength_is_bounded():
    """Cheapest against dearest moves a fund's share by 3x and 1/3x, and drift by 2x and 1/2x: never more."""
    f = lambda score, held: [{"symbol": "A", "aim": 0.5, "held": held, "score": score, "safe": False},  # noqa: E731
                             {"symbol": "B", "aim": 0.5, "held": 1 - held, "score": 0.5, "safe": False}]
    s = advisor.core_split(f(1.0, 0.5), 0.9)["shares"]
    assert s["A"] / s["B"] == pytest.approx(3.0)
    s = advisor.core_split(f(0.0, 0.5), 0.9)["shares"]
    assert s["A"] / s["B"] == pytest.approx(1 / 3)
    s = advisor.core_split(f(0.5, 0.02), 0.9)["shares"]          # A almost unheld: its pull is capped at 2x, B's at 1/sqrt(1.96)
    assert s["A"] / s["B"] == pytest.approx(2.0 / math.sqrt(0.5 / 0.98))
    s = advisor.core_split(f(0.5, 0.98), 0.9)["shares"]
    assert s["A"] / s["B"] == pytest.approx(math.sqrt(0.5 / 0.98) / 2.0)


def _watch(history, quotes, fx=lambda c: 1.0, pot_amount=1000.0, **more):
    return advisor.advise(pot_amount, 0.0, [], {}, history, list(history), quotes, fx, "EUR", {**SETTINGS, **more}, NOW)


def test_hot_needs_both_the_unusual_fall_and_the_distance_from_the_high():
    high = _calm_then([1.0]); high = [p / 0.88 if i > len(high) - 41 else p for i, p in enumerate(high)]   # at its high
    sharp_at_high = high[:-1] + [high[-1] * 0.95]         # unusual, but only 5% under the high
    slow_low = _calm_then([1.0, 0.999])                    # 12% under the high, an ordinary day
    both = _calm_then([1.0, 0.95])
    history = {"SHARP": dated(sharp_at_high), "LOW": dated(slow_low), "BOTH": dated(both)}
    quotes = {k: _quote(v[-1][1], "EUR") for k, v in history.items()}
    a = _watch(history, quotes)
    assert [c["symbol"] for c in a["hot"]] == ["BOTH"] and {c["symbol"] for c in a["near"]} == {"SHARP", "LOW"}
    assert a["near"][0]["symbol"] == "SHARP"               # listed by how unusual the fall is, most unusual first


def test_the_hot_buy_is_every_whole_share_the_pot_affords_at_the_live_price_in_the_accounts_currency():
    prices = _calm_then([1.0, 0.95])
    history = {"H": dated(prices)}
    live = prices[-1] * 0.99                                # the quote has moved on from the history's own last bar
    a = _watch(history, {"H": _quote(live, "EUR")}, pot_amount=5000.0)     # pot 500
    assert a["buy"]["price"] == pytest.approx(live) and a["buy_shares"] == int(500 // live) > 1
    assert a["buy_cost"] == pytest.approx(a["buy_shares"] * live, abs=0.01)
    a = _watch(history, {"H": _quote(live, "USD")}, fx=lambda c: None, pot_amount=5000.0)   # no rate: never "1 USD = 1 EUR"
    assert a["hot"] and a["buy"] is None and a["hot"][0]["price_base"] is None
    a = _watch(history, {"H": _quote(live, "USD")}, fx=lambda c: 0.5, pot_amount=5000.0)
    assert a["buy_shares"] == int(500 // (live * 0.5))


def test_carry_never_reaches_the_opportunity_money():
    a = advisor.advise(500.0, 30.0, [], {}, {}, [], {}, lambda c: 1.0, "EUR", SETTINGS, NOW, carry=200.0)
    assert a["pot"] == pytest.approx(80.0) and a["core_money"] == pytest.approx(650.0)
    assert a["pot"] + a["core_money"] == pytest.approx(500 + 30 + 200)


def test_a_week_old_history_gives_no_score_and_a_jump_up_is_a_jump_too():
    core = [{"symbol": "A", "target": 1, "yahoo": "A.DE"}]
    old = dated(to(wave(), 55.0), END - timedelta(days=8))
    a = advisor.advise(500.0, 0.0, core, {}, {"A.DE": old}, [], {"A.DE": _quote(55.0, "EUR")}, lambda c: 1.0, "EUR", SETTINGS, NOW)
    assert a["funds"]["A"]["score"] is None and any("missing or stale" in g for g in a["gaps"])
    fresh = dated(to(wave(), 55.0), END - timedelta(days=1))
    up = {**_quote(55.0 * 5, "EUR")}                         # a reverse split: five times the last close
    a = advisor.advise(500.0, 0.0, core, {}, {"A.DE": fresh}, [], {"A.DE": up}, lambda c: 1.0, "EUR", SETTINGS, NOW)
    assert a["jumps"] == ["A.DE"] and a["funds"]["A"]["score"] is None


def test_a_bar_that_was_live_is_not_a_close_on_a_later_day_even_without_a_quote():
    """A core fund with no quote is still checked for a hot fall from its history alone: not from a mid-session bar."""
    prices = _calm_then([1.0, 0.95])
    core = [{"symbol": "A", "target": 1, "yahoo": "F"}]
    history = {"F": dated(prices, END - timedelta(days=1))}
    go = lambda meta: advisor.advise(100.0, 0.0, core, {}, history, [], {}, lambda c: 1.0, "EUR", SETTINGS, NOW, history_meta=meta)  # noqa: E731
    assert go({"F": {"live": D(-1), "fetched": D(-1)}})["inexact"] == {"intraday": ["F"]}
    assert [c["symbol"] for c in go({"F": {"live": None, "fetched": D(0)}})["hot"]] == ["F"]


def test_the_mark_of_another_listing_never_prices_the_named_one():
    """The owner named A.DE; the holding is a London line with only IBKR's mark: that mark is not A.DE's price."""
    row = {"value_base": 1000.0, "price": 70.0, "fx": 0.9, "currency": "USD", "source": "IBKR", "yahoo": "A.L", "history_symbol": None}
    a = _one({"A": row}, {})
    assert a["funds"]["A"]["price_local"] is None and a["counts"] == {} and any("no price in EUR" in g for g in a["gaps"])


def test_a_dividend_or_a_missed_session_brings_the_history_in_early(ticking):
    service, web, clock, home, config = ticking
    count = lambda: len([u for u, p in web.calls if u.endswith("/CALM") and p.get("range") == "5y"])  # noqa: E731
    _run(service, clock, 9.2)                                 # past midnight: fetched on the 7th, nothing live
    service.refresh_watch = lambda cfg: None                  # the quote stays as this test sets it
    quote = service.state["watch_quotes"]["CALM"]
    base = count()
    _run(service, clock, 2)
    assert count() == base                                    # nothing to fetch early
    quote.update(session="2026-11-09", previous_session="2026-11-06", events=["2026-11-09"])
    _run(service, clock, 2)
    assert count() == base                                    # an event on the fetch day's later date, but still the 7th
    clock["now"] += 2 * DAY                                    # the 9th: after the dividend's day began
    service.state["history_at"]["CALM"] = clock["now"] - 3600  # not due by age
    service.state["history_live"]["CALM"]["fetched"] = "2026-11-08"
    service.tick()
    assert count() == base + 1
    quote.update(events=[], session="2026-11-10", previous_session="2026-11-09")   # the history ends on the 6th: behind
    service.state["history_live"]["CALM"]["fetched"] = "2026-11-09"
    clock["now"] += 3700
    service.tick()
    assert count() == base + 2


def test_a_hot_fund_the_pot_cannot_buy_gets_no_buy_instruction(adv):
    service, web, home, config = adv
    _, text = service.answer("advise", amount=100.0)          # pot 10 EUR: CHIPX costs more
    assert "Hot now: 1." in text and "Suggested: keep the opportunity money (10.00 EUR) as cash" in text
    assert "find out WHY" not in text and "buy it once" not in text


# ---------------------------------------------------------------- second review round (the fixes' own gaps)

def test_the_service_hands_the_history_marks_to_the_advisor(adv):
    """Second review: dropping history_meta from _advise failed no test: the live-bar rule was unwired in the live path."""
    service, _, _, _ = adv
    assert service.state["history_live"]["CALM"]["live"] == "2026-11-06"
    service.clock = lambda: NOW + 0.8 * DAY                                   # the next morning, history not refetched yet
    service.state["watch_quotes"]["CALM"].update(session="2026-11-07", previous_session="2026-11-06", at=NOW + 0.8 * DAY)
    _, text = service.answer("advise", amount=500.0)
    assert "its history's last bar is a price from during that session, not its close: CALM." in text


def test_the_exchanges_own_day_decides_when_a_session_is_over(ticking):
    """Every live fund trades at UTC+1 or +2: at 22:30 UTC its day is already tomorrow."""
    service, web, clock, home, config = ticking
    late = NOW + 7.5 * 3600                                                    # 22:30 UTC on the 6th
    service.state["history_at"]["CALM"] = late - 7200
    service.state["history_try_at"]["CALM"] = 0
    service.state["history_live"]["CALM"] = {"live": "2026-11-06", "fetched": "2026-11-06", "offset": 7200}
    assert service._history_due("CALM", late) == "early"
    service.state["history_live"]["CALM"]["offset"] = 0
    assert service._history_due("CALM", late) is None
    # the fetch day is the exchange's too: a history fetched at 22:30 UTC on a UTC+2 exchange was fetched "tomorrow"
    real = market.fetch_chart
    market_day = {}

    def chart(name, get, loads, span="5d"):
        out = real(name, get, loads, span=span)
        if span == "5y":
            out["offset"] = 7200
            market_day[name] = out["closes"][-1][0]
        return out
    import service as module
    original, module.market.fetch_chart = module.market.fetch_chart, chart
    try:
        clock["now"] = late
        service.state["history_at"].clear()
        service.state["history_try_at"].clear()
        service.refresh_history(service.config())
    finally:
        module.market.fetch_chart = original
    assert service.state["history_live"]["CALM"] == {"live": None, "fetched": "2026-11-07", "offset": 7200}


def test_event_days_are_the_exchanges_own():
    body = json.loads(_chart(100.0, "EUR", closes=(90.0, 95.0, 100.0), offset=7200))
    late = int(NOW - DAY + 8 * 3600)                                           # 23:00 UTC on the 5th = 01:00 on the 6th there
    body["chart"]["result"][0]["events"] = {"dividends": {"x": {"amount": 0.5, "date": late}}}
    quote = market.fetch_chart("F", lambda url, params: json.dumps(body), json.loads)
    assert quote["events"] == ["2026-11-06"]


def test_the_newest_public_price_wins_either_way_and_only_of_the_named_listing():
    row = {"value_base": 1000.0, "price": 56.0, "fx": 1.0, "currency": "EUR", "source": "public", "price_at": NOW - 600,
           "yahoo": "A.DE", "history_symbol": "A.DE"}
    assert _one({"A": row}, {"A.DE": _quote(55.0, "EUR")}, yahoo=None)["funds"]["A"]["price_local"] == 55.0
    assert _one({"A": {**row, "price_at": NOW + 600}}, {"A.DE": _quote(55.0, "EUR")}, yahoo=None)["funds"]["A"]["price_local"] == 56.0
    other = {**row, "yahoo": "A.L", "history_symbol": "A.L", "price": 70.0, "price_at": NOW + 600}   # newer, but another listing
    assert _one({"A": other}, {"A.DE": _quote(55.0, "EUR")})["funds"]["A"]["price_local"] == 55.0
    zero = {**row, "price": 0, "price_at": NOW + 600}                                                 # newer, but no price at all
    assert _one({"A": zero}, {"A.DE": _quote(55.0, "EUR")}, yahoo=None)["funds"]["A"]["price_local"] == 55.0


def test_a_listing_the_holdings_side_rejected_never_prices_the_fund():
    """Second review: holding in EUR (mark 49.70), Yahoo's line in USD at 55.00, rejected for the holding's value but
    used for the buy: "9 share(s) at about 55.00 USD ... needs a conversion", no gap line."""
    row = {"value_base": 1000.0, "price": 49.7, "fx": 1.0, "currency": "EUR", "source": "IBKR", "price_date": "2026-11-05",
           "price_note": "Yahoo quotes A.DE in USD, the holding is in EUR", "yahoo": "A.DE", "history_symbol": None}
    usd = {"A.DE": _quote(55.0, "USD")}
    a = _one({"A": row}, usd, fx=lambda c: {"EUR": 1.0, "USD": 0.9}.get(c))    # the owner named that listing
    assert a["counts"] == {} and any("is quoted in USD while your holding is in EUR" in g for g in a["gaps"])
    a = _one({"A": row}, usd, yahoo=None, fx=lambda c: {"EUR": 1.0, "USD": 0.9}.get(c))   # none named: unconfirmed, so unused
    f = a["funds"]["A"]
    assert (f["yahoo"], f["price_local"], f["price_source"]) == (None, 49.7, "IBKR") and a["counts"] == {"A": 9}


def test_the_close_before_a_long_closure_still_prices_and_is_checked():
    """Second review: Thursday's close is the latest price until Tuesday's open when Friday and Monday are closed
    (Xetra 2026-12-28, 2027-01-04): no core price on Monday evening, no hot check all Tuesday."""
    prices = _calm_then([1.0, 0.95])
    core = [{"symbol": "A", "target": 1, "yahoo": "F"}]
    history = {"F": dated(prices, END - timedelta(days=5))}
    meta = {"F": {"live": None, "fetched": D(-4), "offset": 0}}
    thursday = {**_quote(prices[-1], "EUR"), "session": D(-5), "previous_session": D(-6), "at": NOW - 5 * DAY}
    a = advisor.advise(1000.0, 0.0, core, {}, history, [], {"F": thursday}, lambda c: 1.0, "EUR", SETTINGS, NOW, history_meta=meta)
    assert a["counts"] == {"A": int(900 // prices[-1])} and [c["symbol"] for c in a["hot"]] == ["F"] and not a["inexact"]
    tuesday = {**_quote(prices[-1] * 0.99, "EUR"), "session": D(0), "previous_session": D(-5)}   # the reopening: 5 days on
    a = advisor.advise(1000.0, 0.0, core, {}, history, [], {"F": tuesday}, lambda c: 1.0, "EUR", SETTINGS, NOW, history_meta=meta)
    assert a["checked"] == 1 and not a["inexact"] and a["funds"]["A"]["last"] == D(0)
    week = {**thursday, "session": D(-7), "previous_session": D(-8)}
    a = advisor.advise(1000.0, 0.0, core, {}, {"F": dated(prices, END - timedelta(days=7))}, [], {"F": week}, lambda c: 1.0, "EUR", SETTINGS, NOW)
    assert a["unusable"] == ["F"]                                              # a week: not "now" any more


def test_a_five_day_old_price_is_used_and_dated(adv):
    service, _, _, _ = adv
    for quote in service.state["watch_quotes"].values():
        quote["at"] = NOW - 5 * DAY
    del service.state["quotes"]["WRLD.DE"]
    _, text = service.answer("advise", amount=500.0)
    assert "EMRG: no price in EUR" not in text and "[public price, delayed, of 2026-11-01 15:00 UTC]" in text


def test_a_close_the_history_already_holds_is_not_replaced_by_an_earlier_quote():
    """Second review: history ends at today's real close (unchanged), the quote of the same session is six hours
    old at -7%: "hot: -7% over 1 day"."""
    prices = _calm_then([1.0, 1.0])
    stale = {**_quote(prices[-1] * 0.93, "EUR"), "previous_session": D(-1)}
    a = _hot(dated(prices), stale, {"F": {"live": None, "fetched": D(1), "offset": 0}})
    assert a["hot"] == [] and a["checked"] == 1 and not a["inexact"]
    a = _hot(dated(prices), stale, {"F": {"live": D(0), "fetched": D(0), "offset": 0}})   # the bar was live: the quote is the price
    assert [c["symbol"] for c in a["hot"]] == ["F"]


def test_a_live_bar_is_todays_price_on_its_own_day():
    prices = _calm_then([1.0, 0.95])
    core = [{"symbol": "A", "target": 1, "yahoo": "F"}]
    a = advisor.advise(100.0, 0.0, core, {}, {"F": dated(prices)}, [], {}, lambda c: 1.0, "EUR", SETTINGS, NOW,
                       history_meta={"F": {"live": D(0), "fetched": D(0)}})
    assert [c["symbol"] for c in a["hot"]] == ["F"] and not a["inexact"]


def test_each_rate_limit_guard_stands_alone(ticking):
    """Second review: the three 429 mechanisms masked each other; each survived removal alone."""
    service, web, clock, home, config = ticking
    yahoo = lambda: len([u for u, _ in web.calls if "yahoo" in u])  # noqa: E731
    cfg = service.config()

    def limited(url, params):
        web.calls.append((url, dict(params)))
        raise market.RateLimited("HTTP 429")
    real = service.get
    # 1. a 429 in the watch round sets the pause
    service.get = limited
    service.refresh_watch(cfg)
    assert service.state["rate_pause_until"] == clock["now"] + svc.RATE_LIMIT_PAUSE
    # 2. a 429 in the price round sets it too
    service.state["rate_pause_until"] = 0
    service.refresh_prices(cfg)
    assert service.state["rate_pause_until"] == clock["now"] + svc.RATE_LIMIT_PAUSE
    # 3. and one in the history round, for all three
    service.state.update(rate_pause_until=0, history_pause_until=0)
    service.state["history_at"].clear()
    service.state["history_try_at"].clear()
    service.refresh_history(cfg)
    assert service.state["rate_pause_until"] == service.state["history_pause_until"] == clock["now"] + svc.RATE_LIMIT_PAUSE
    # while paused, no round asks Yahoo anything, however overdue each is
    service.get = real
    service.state.update(prices_at=0, watch_at=0, history_pause_until=0)
    service.state["history_at"].clear()
    service.state["history_try_at"].clear()
    before = yahoo()
    service.tick()
    assert yahoo() == before
    clock["now"] += svc.RATE_LIMIT_PAUSE + 1
    service.tick()
    assert yahoo() > before + 5


def test_bad_values_in_the_state_file_do_not_stop_the_refreshes(adv):
    service, _, home, _ = adv
    state = json.loads((home / "state.json").read_text())
    state.update(rate_pause_until=NOW + 10 * DAY)                              # a clock jump: would block every round for days
    state["history_early"]["CALM"] = "three"
    state["history_at"]["CALM"] = None
    state["history_live"]["CALM"] = 7
    (home / "state.json").write_text(json.dumps(state))
    again = svc.Service(home, service.token_file, get=service.get, clock=lambda: NOW, sleep=lambda _s: None)
    assert again.state["rate_pause_until"] == 0
    assert "CALM" not in again.state["history_early"] and "CALM" not in again.state["history_at"] and "CALM" not in again.state["history_live"]
    assert again._history_due("CALM", NOW + 3700) == "age"   # past the hourly retry gap


def test_an_override_symbol_is_upper_cased_like_every_other():
    assert svc.clean_config({"symbol_overrides": {"ACME": "acme.de"}})["symbol_overrides"] == {"ACME": "ACME.DE"}


def test_a_fund_held_on_another_listing_in_another_currency_is_still_priced_by_the_named_one():
    """The currency guard is for the SAME listing only: holding the London line in USD and naming the Xetra line in
    EUR is an ordinary setup, not a mis-mapped symbol."""
    row = {"value_base": 1000.0, "price": 60.0, "fx": 0.9, "currency": "USD", "source": "IBKR", "price_date": "2026-11-05",
           "yahoo": "A.L", "history_symbol": "A.L"}
    a = _one({"A": row}, {"A.DE": _quote(55.0, "EUR")})
    assert a["funds"]["A"]["price_local"] == 55.0 and a["counts"] == {"A": 8} and not any("is quoted in" in g for g in a["gaps"])


# ---------------------------------------------------------------- third review round

def test_one_session_has_one_price_and_a_quote_far_from_its_close_is_a_jump():
    """Third review: with the session's close in the history the fall came from the close while the share count and
    the "last price" came from the earlier quote; and a quote 40% off that close passed the jump guard."""
    prices = _calm_then([1.0, 0.93])
    earlier = {**_quote(prices[-1] * 1.05, "EUR"), "previous_session": D(-1)}
    a = _hot(dated(prices), earlier, {"F": {"live": None, "fetched": D(1), "offset": 0}})
    assert [c["price"] for c in a["hot"]] == [prices[-1]]
    far = {**earlier, "price": prices[-1] * 0.6}
    a = _hot(dated(prices), far, {"F": {"live": None, "fetched": D(1), "offset": 0}})
    assert a["jumps"] == ["F"] and a["hot"] == [] and a["checked"] == 0
    # without a fetch day on record the bar is not known to be a close: the quote is the price
    a = _hot(dated(prices), earlier, {"F": {"live": None}})
    assert [c["price"] for c in a["hot"] + a["near"]] == [earlier["price"]]


def test_a_hole_in_the_data_is_not_one_day():
    """Third review: the quote names the last session WITH a close as its previous one, so a nine-day hole in both
    answers was joined as "over 1 day"."""
    prices = _calm_then([1.0, 0.94])
    for gap, problem in ((5, None), (6, "behind"), (9, "behind")):
        history = dated(prices[:-1], END - timedelta(days=gap)) + [(D(0), prices[-1])]
        quote = {**_quote(prices[-1], "EUR"), "previous_session": D(-gap)}
        a = _hot(history, quote, {"F": {"live": D(0), "fetched": D(0), "offset": 0}})
        assert a["inexact"] == ({problem: ["F"]} if problem else {}), gap
    # no previous session named: four days on trust, five is behind
    for gap, behind in ((4, False), (5, True)):
        history = dated(prices[:-1], END - timedelta(days=gap))
        quote = {k: v for k, v in _quote(prices[-1], "EUR").items() if k != "previous_session"}
        a = _hot(history, quote, {})
        assert a["inexact"] == ({"behind": ["F"]} if behind else {"unknown": ["F"]}), gap


def test_a_five_day_price_is_the_limit():
    prices = _calm_then([1.0, 0.95])
    core = [{"symbol": "A", "target": 1, "yahoo": "F"}]
    for days, usable in ((5, True), (6, False)):
        quote = {**_quote(prices[-1], "EUR"), "session": D(-days), "previous_session": D(-days - 1), "at": NOW - days * DAY}
        a = advisor.advise(1000.0, 0.0, core, {}, {"F": dated(prices, END - timedelta(days=days))}, [], {"F": quote},
                           lambda c: 1.0, "EUR", SETTINGS, NOW, history_meta={"F": {"live": None, "fetched": D(1 - days)}})
        assert (a["unusable"] == []) is usable, days


def test_a_held_fund_whose_listing_no_quote_has_judged_yet_keeps_its_public_price():
    """Third review: with no listing named and no holdings quote yet (the first minutes, a failing fetch) the fund
    lost its score and its public price, though the watchlist had both."""
    row = {"value_base": 1000.0, "price": 50.0, "fx": 1.0, "currency": "EUR", "source": "IBKR", "price_date": "2026-11-05",
           "price_note": "no public price yet", "yahoo": "A.DE", "history_symbol": None, "listing_unjudged": True}
    a = _one({"A": row}, {"A.DE": _quote(55.0, "EUR")}, yahoo=None)
    assert (a["funds"]["A"]["yahoo"], a["funds"]["A"]["price_local"], a["funds"]["A"]["price_source"]) == ("A.DE", 55.0, "public")
    a = _one({"A": {**row, "listing_unjudged": False}}, {"A.DE": _quote(55.0, "EUR")}, yahoo=None)
    assert (a["funds"]["A"]["yahoo"], a["funds"]["A"]["price_local"]) == (None, 50.0)


def test_the_valuation_says_when_a_listing_is_still_unjudged(adv):
    service, _, _, _ = adv
    rows = {r["symbol"]: r for r in service.valued(service.config())["positions"]}
    assert rows["WRLD"]["listing_unjudged"] is False
    del service.state["quotes"]["WRLD.DE"]
    rows = {r["symbol"]: r for r in service.valued(service.config())["positions"]}
    assert rows["WRLD"]["listing_unjudged"] is True and rows["WRLD"]["history_symbol"] is None


def test_stamps_from_the_future_or_not_numbers_do_not_stop_the_rounds(adv):
    service, _, home, _ = adv
    state = json.loads((home / "state.json").read_text())
    state["history_try_at"] = {"CALM": NOW + 30 * DAY, "DIP": "soon"}
    state["watch_tried"] = {"CALM": NOW + 30 * DAY, "DIP": True, "EMRG": NOW - 60}
    state["history_at"]["DIP"] = NOW + 30 * DAY
    text = json.dumps(state).replace('"rate_pause_until": 0', '"rate_pause_until": NaN')
    assert "NaN" in text
    (home / "state.json").write_text(text)
    again = svc.Service(home, service.token_file, get=service.get, clock=lambda: NOW, sleep=lambda _s: None)
    assert again.state["history_try_at"] == {} and again.state["watch_tried"] == {"EMRG": NOW - 60}
    assert "DIP" not in again.state["history_at"] and again.state["rate_pause_until"] == 0


async def test_true_is_not_one_euro(adv_tool):
    from ghost_agent.tools.portfolio import tool_portfolio
    result = await tool_portfolio(action="advise", amount=True)
    assert result.startswith("Error: portfolio 'amount' must be one plain number")
    result = await tool_portfolio(action="advise", amount=500, carry=True)
    assert result.startswith("Error: portfolio 'carry' must be one plain number")


def test_the_most_unusual_fall_comes_first_whatever_the_watchlist_order():
    from tests.test_4vh_advisor import crash
    settings = {"opportunity": 0.1, "max_drift": 0.25, "hot_z": -2.0, "hot_fall": -0.1}
    history = {"MILD": dated(crash(wave(), 0.15, 5)), "WILD": dated(crash(wave(), 0.24, 5))}
    quotes = {name: {**_quote(history[name][-1][1], "EUR"), "previous_session": D(-1)} for name in history}
    for watch in (["MILD", "WILD"], ["WILD", "MILD"]):
        a = advisor.advise(100.0, 0.0, [], {}, history, watch, quotes, lambda c: 1.0, "EUR", settings, NOW)
        names = [c["symbol"] for c in a["hot"] + a["near"]]
        assert names == ["WILD", "MILD"] and a["hot"][0]["worst"]["z"] < (a["hot"] + a["near"])[1]["worst"]["z"], watch


@pytest.mark.parametrize("text", ["0.500.000", "0,500.50", "000'500", "0 500 000"])
def test_a_grouped_number_does_not_start_with_zero(text):
    from ghost_agent.tools.portfolio import _number
    assert _number(text, 0.0) is None


async def test_a_wrapped_unexpected_error_still_raises(monkeypatch, tmp_path):
    """anyio ≥4.16 wraps connect errors in an ExceptionGroup: unwrapped only when every leaf is expected."""
    import contextlib
    try:
        from builtins import ExceptionGroup          # 3.11+
    except ImportError:
        from exceptiongroup import ExceptionGroup
    from ghost_agent.tools import portfolio as P
    from ghost_agent.utils import egress_guard
    key = tmp_path / "key"
    key.write_text("k\n")
    monkeypatch.setenv("GHOST_PORTFOLIO_KEY_FILE", str(key))
    monkeypatch.setenv("GHOST_PORTFOLIO_URL", "http://127.0.0.1:1")
    for leaves, raises in (([OSError("refused")], False), ([OSError("x"), RuntimeError("bug")], True)):
        @contextlib.asynccontextmanager
        async def boom(*a, _l=leaves, **k):
            raise ExceptionGroup("connect", [ExceptionGroup("inner", _l)])
            yield
        monkeypatch.setattr(egress_guard, "async_client", boom)
        if raises:
            with pytest.raises(ExceptionGroup):
                await P.tool_portfolio(action="status")
        else:
            assert (await P.tool_portfolio(action="status")).startswith(
                "Error: the portfolio service didn't answer (OSError)")
