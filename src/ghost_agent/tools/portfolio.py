"""The owner's IBKR portfolio, read from the separate ibkr-service over the tailnet (§4TI).

The agent holds no IBKR secret and makes no IBKR connection: the service does that, on the normal internet,
by the operator's choice. This tool only reads the service's text, and every figure in it is computed there.
It has no way to place an order, because the service has no such route.
"""
from __future__ import annotations
try:
    _ExcGroup = BaseExceptionGroup  # builtin on 3.11+
except NameError:  # 3.10: the backport is anyio's own dependency
    from exceptiongroup import BaseExceptionGroup as _ExcGroup  # pylint: disable=import-error

import math
import os
import re

from ..utils.logging import requester_is_member

DEFAULT_KEY_FILE = "~/Data/AI/.ibkr_service_key"
ACTIONS = ("summary", "position", "health", "forecast", "review", "advise", "status")
MAX_AMOUNT = 10_000_000
#: No reply is near this long (advise is 4,000 to 5,000 characters): a runaway answer must not fill the context.
MAX_TEXT = 40_000
MAX_KEY_BYTES = 4096
#: An amount written out is a few characters. Longer text is not read at all (a long run of spaces made the
#: marker pattern take a minute, on the event loop).
MAX_NUMBER_TEXT = 40
_SYMBOL_RE = re.compile(r"[A-Za-z0-9 ./\-]{1,32}")

PORTFOLIO_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "portfolio",
        "description": (
            "The owner's own brokerage holdings, from their read-only IBKR service. Use it for their stocks, "
            "portfolio, gains and losses, and for what deserves a look. Actions: 'summary' (holdings, value, "
            "gains, cash, dividends), 'position' (one holding; needs symbol), 'health' (concentration, currency "
            "mix, volatility, past falls, comparison with an index), 'forecast' (ranges from past returns, for "
            "one symbol or the whole mix), 'review' (fixed-rule prompts, each with its reason and the case "
            "against acting), 'advise' (how to split a sum the owner is about to invest: needs amount, in the "
            "account's currency; optional reserve, opportunity cash they already hold; optional carry, the core's "
            "leftover from last time), 'status' (is the service "
            "working). It reads only and cannot trade. Report its figures, names, dates and caveats as they are: "
            "never compute your own or name a holding from memory. Only 'advise' suggests buys, and only its own "
            "amounts: never change them, and never turn a prompt or a range into a buy or sell instruction or a "
            "price prediction. When 'advise' names a hot fall, search the news for why that name fell, open and read "
            "at least one page from an established news or financial outlet before naming a cause, and name that "
            "source. A claim seen only in search snippets or on one fringe site is an unconfirmed rumour: say so. "
            "Say when you found no reason. Relay the reply's NEXT TIME line: the service doesn't remember the "
            "carry and the opportunity cash, so the owner must give them next time. For 'advise', amount is the NEW "
            "money only: never add the carry or the opportunity cash into it, and pass each number as a plain number "
            "in the account's currency, as the owner gave it. If the owner's figure could be read two ways (1.500 or "
            "1,500: fifteen hundred, or one and a half?) or is in another currency, don't call 'advise': ask the "
            "owner first, and never convert a currency yourself. Call 'advise' once for a given sum, opportunity "
            "cash and carry: a repeat returns the same buys, not more."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(ACTIONS)},
                "symbol": {"type": "string", "description": "A ticker the owner holds. Required for 'position', optional for 'forecast'."},
                "amount": {"type": "number", "description": "For 'advise': the new sum to invest now, in the account's currency, without carry or opportunity cash."},
                "reserve": {"type": "number", "description": "For 'advise', optional: opportunity cash the owner already holds aside."},
                "carry": {"type": "number", "description": "For 'advise', optional: the core's leftover the owner carried over from last time (goes to the core only)."},
            },
            "required": ["action"],
        },
    },
}


def portfolio_settings() -> tuple:
    return (os.environ.get("GHOST_PORTFOLIO_URL", "").strip().rstrip("/"),
            os.environ.get("GHOST_PORTFOLIO_KEY_FILE", DEFAULT_KEY_FILE).strip())


def _read_key(key_file: str) -> str:
    """The service key, or "" when the file is missing, unreadable or not a plain ASCII key. §4VZ: a key file
    that was not UTF-8 raised out of `portfolio_configured`, which every request's tool list calls, and a key with
    a byte-order mark made every call raise instead of saying the tool isn't configured."""
    try:
        with open(os.path.expanduser(key_file), "rb") as handle:
            raw = handle.read(MAX_KEY_BYTES + 1)  # every request's tool list reads this: never a whole large file
        key = raw.decode("utf-8").strip()
    except (OSError, ValueError):
        return ""
    plain = len(raw) <= MAX_KEY_BYTES and key.isascii() and key.isprintable() and not any(c.isspace() for c in key)
    return key if plain else ""


def portfolio_configured() -> bool:
    """True when the URL is set and the key file holds a key. Configuration only, never reachability."""
    url, key_file = portfolio_settings()
    return bool(url and _read_key(key_file))


#: A sum that names another currency. It only picks the error's wording: the number grammar refuses it anyway.
_FOREIGN_MONEY_RE = re.compile(r"[$£¥₹₩₽]|\b(?:USD|GBP|CHF|JPY|CAD|AUD|SEK|NOK|DKK|PLN|dollars?|pounds?|francs?|yen)\b", re.IGNORECASE)
_EURO = r"(?:€|euros?|eur)"
_DIGITS = r"[0-9]+"
#: Thousands in groups of three, at least TWO groups after the first ("1.500.000", "1 500 000"), or one group WITH a
#: decimal part of the other mark ("1.500,50", "1,500.50", "1 500,50"). One group alone is refused whatever the mark:
#: "1.500" and "1,500" are fifteen hundred to one reader and one and a half to another (a comma is the decimal mark
#: in a euro country), and "500 600" may be two numbers. Only the Swiss apostrophe ("1'500") has one reading.
_GROUPED = r"[1-9][0-9]{0,2}(?:(?P<sep>[.,' ])[0-9]{3})(?:(?P=sep)[0-9]{3})*"


def _plain_number(text: str):
    """One amount as a float string, or None. "500", "500 EUR", "€1500", "1500.50", "2,50", "1.500,50",
    "1,500.50", "1'500", "1.500.000" are read; anything that could be two numbers or two readings is not.

    §4VZ: the euro marker was deleted from anywhere and spaces were dropped, so "500 EUR 50" was 50,050 and
    "500 600" was 500,600; and a dot before three digits always meant thousands, so a carried-over "37.125"
    was 37,125. One marker at one end, one number, and no guessing between thousands and decimals."""
    if len(text) > MAX_NUMBER_TEXT:
        return None
    body = text.replace("\u00a0", " ").replace("\u202f", " ").strip()  # the no-break spaces of printed numbers
    lead, trail = re.match(rf"(?i){_EURO}\s*", body), re.search(rf"(?i)\s*{_EURO}$", body)
    if lead and trail and lead.end() <= trail.start():
        return None  # a marker at both ends: not one plain amount
    body = body[lead.end():] if lead else body[:trail.start()] if trail else body
    plain = re.fullmatch(rf"({_DIGITS})(?:[.,]([0-9]{{1,2}}))?", body)
    if plain:
        return plain.group(1) + (f".{plain.group(2)}" if plain.group(2) else "")
    grouped = re.fullmatch(rf"(?P<whole>{_GROUPED})(?:(?P<mark>[.,])(?P<cents>[0-9]{{1,2}}))?", body)
    if not grouped or grouped.group("mark") == grouped.group("sep"):
        return None
    whole = grouped.group("whole")
    groups = len(re.findall(r"[.,' ][0-9]{3}", whole))
    if groups == 1 and not grouped.group("mark") and grouped.group("sep") != "'":
        return None  # "1.500" / "1,500" / "37.125": thousands or decimals? "500 600": one number or two? Never guessed
    whole = re.sub(r"[.,' ]", "", whole)
    return whole + (f".{grouped.group('cents')}" if grouped.group("cents") else "")


def _number(value, low: float):
    """A finite number in [low, MAX_AMOUNT], or None. Text must be one amount in the account's currency."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = _plain_number(value)
    if not isinstance(value, (str, int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):  # OverflowError: an int too large for a float
        return None
    if not math.isfinite(number) or not low <= number <= MAX_AMOUNT:
        return None
    # money has whole cents. A number with more decimals is a misread: the owner's "37.125" (thirty-seven
    # thousand) arrives as the NUMBER 37.125 when the model doesn't quote it, and rounding it to 37.12 hid that
    if abs(number * 100 - round(number * 100)) > 1e-6:
        return None
    return number


def _absent(value) -> bool:
    """An argument the model left out, or filled with an empty default: nothing, zero, "0", " ", [] or {}."""
    if value is None or isinstance(value, bool) and not value:
        return True
    if isinstance(value, (list, dict, tuple)):
        return not value
    if isinstance(value, str):
        return not value.strip() or _number(value, 0.0) == 0
    return isinstance(value, (int, float)) and value == 0


def _number_error(name: str, value, low_text: str) -> str:
    """Why a number was refused, in words that don't send the model off to convert or guess (§4VZ: the old text
    said "convert a sum in another currency first", and the agent has no exchange rate to convert with)."""
    if isinstance(value, str) and _FOREIGN_MONEY_RE.search(value):
        return (f"Error: portfolio '{name}' looks like a sum in another currency. The service works in the account's "
                "currency only. Don't convert it yourself: ask the owner for the sum in the account's currency.")
    return (f"Error: portfolio '{name}' must be one plain number {low_text} in the account's currency, written like 1500 or "
            "1500.50, with at most two decimals. If the owner's figure could be read two ways (1.500 or 1,500), ask "
            "them which they mean.")


async def tool_portfolio(action: str = "summary", symbol: str = "", amount=None, reserve=None, carry=None, context=None,
                         **_ignored) -> str:
    if requester_is_member():  # the allowlist's wall, held at the data too
        return "Error: the portfolio is the owner's private data and isn't available on this channel."
    action = str(action or "summary").strip().lower()
    if action not in ACTIONS:
        return f"Error: unknown portfolio action {action!r}. Use one of: {', '.join(ACTIONS)}."
    symbol = str(symbol or "").strip()
    given = {name: value for name, value in (("amount", amount), ("reserve", reserve), ("carry", carry)) if not _absent(value)}
    note = ""
    if action == "advise":
        # advise takes no symbol: the plan in the service's config decides what is bought (§4VZ: a symbol was
        # checked as a ticker and then dropped, so "SPYI:XETRA" was refused for an argument advise never uses)
        if symbol:
            note = "\n(The symbol was ignored: 'advise' splits by the owner's configured plan, not by a symbol.)"
        if "amount" not in given or (money := _number(amount, 0.01)) is None:
            return _number_error("amount", amount, "above 0")
        params = {"amount": f"{money:.2f}"}
        for name in ("reserve", "carry"):
            if name in given:
                held = _number(given[name], 0.0)
                if held is None:
                    return _number_error(name, given[name], "of 0 or more")
                params[name] = f"{held:.2f}"
    else:
        if given:
            # §4VZ: {"amount": 500} with no action answered with a summary, and the sum was dropped without a word
            return (f"Error: portfolio action {action!r} takes no {' / '.join(given)}: those belong to action 'advise'. "
                    "To split a sum, call action 'advise' with amount.")
        if symbol and not _SYMBOL_RE.fullmatch(symbol):
            return "Error: that doesn't look like a ticker symbol."
        if action == "position" and not symbol:
            return "Error: portfolio action 'position' needs a symbol."
        params = {"symbol": symbol} if symbol else {}
    url, key_file = portfolio_settings()
    key = _read_key(key_file)
    if not url or not key:
        return "Error: the portfolio service isn't configured on this agent."
    import httpx
    from ..core.llm import compute_tor_proxy
    target = f"{url}/v1/{action}"
    from ..utils.egress_guard import credential_refusal
    # §4XC r2/r3: the key never goes through Tor or to an unlisted name — checked for EVERY
    # URL: one with no readable host (`http://10.0.0.5\@8.8.8.8`) is refused here, since httpx
    # still reads a host from it and the routing would send the key through Tor.
    _refused = credential_refusal(target)
    if _refused:
        return f"Error: the portfolio service isn't reachable safely: {_refused}."
    try:
        # A tailnet address stays direct and anything public goes through Tor: the agent's normal rule.
        proxy = compute_tor_proxy(target, getattr(context, "tor_proxy", None))
        # trust_env off: a proxy variable in the agent's environment must never carry the key somewhere else
        from ..utils.egress_guard import async_client
        async with async_client(proxy=proxy, timeout=20.0, follow_redirects=False, trust_env=False) as client:
            response = await client.get(target, params=params or None,
                                        headers={"X-Ibkr-Service-Key": key})
    except Exception as exc:  # noqa: BLE001 — narrowed below; anything else re-raises
        # anyio ≥4.16 wraps a connect failure (a port of 99999 → OverflowError) in an ExceptionGroup
        # from its connect TaskGroup: unwrap it, and answer only when every leaf is one we expect.
        _expected = (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, OverflowError)
        leaves = [exc]
        while any(isinstance(x, _ExcGroup) for x in leaves):
            leaves = [y for x in leaves for y in (getattr(x, "exceptions") if isinstance(x, _ExcGroup) else [x])]
        if not all(isinstance(x, _expected) for x in leaves):
            raise
        return f"Error: the portfolio service didn't answer ({type(leaves[0]).__name__}). No figures are available right now."
    if response.status_code == 401:
        return "Error: the portfolio service refused this agent's key."
    try:
        body = response.json()
        text = body["text"]
        ok = response.status_code == 200 and body.get("ok") is True
    except (ValueError, KeyError, TypeError):
        return f"Error: the portfolio service sent an unreadable answer (HTTP {response.status_code})."
    if not isinstance(text, str) or not text.strip():  # null read as the word "None", and "" as a success
        return f"Error: the portfolio service sent an unreadable answer (HTTP {response.status_code})."
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT] + "\n[cut here: the service's answer was longer than any real one]"
    return text + note if ok else f"Error: {text}"
