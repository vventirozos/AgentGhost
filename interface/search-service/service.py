"""search-service: web search for the agent through the Brave Search API, served over the tailnet.

The agent holds no Brave key and makes no request to Brave. This service holds the key, uses the normal
internet by the operator's choice, and answers three read-only routes. It keeps no search text: none in
the log, none on disk; the answer cache lives in memory and is gone at restart.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import html
import http.client
import json
import logging
import math
import os
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import OrderedDict
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

log = logging.getLogger("search-service")

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
UPSTREAM_TIMEOUT = 10.0        # seconds for one call to Brave
QUEUE_WAIT = 8.0               # the longest a request waits for its turn at Brave before it is told "busy"
MIN_INTERVAL = 1.05            # the plan allows one call a second; the response headers can only widen this
RETRY_WAIT_MAX = 2.0           # a 429 with a reset beyond this is reported, not waited out
CACHE_TTL = 900.0              # an identical search inside 15 minutes costs no quota
CACHE_MAX = 256
MAX_QUERY_CHARS = 400          # Brave's own limits: 400 characters, 50 words
MAX_QUERY_WORDS = 50
MAX_ANSWER_BYTES = 2_000_000   # a search answer is tens of kilobytes
QUOTA_RECHECK = 3600.0         # a "month is spent" older than this is asked again: the key or plan may have changed
HANDLER_TIMEOUT = 30           # a peer that connects and says nothing does not keep a thread
LONG_WINDOW = 86400            # a rate window at least this long is the plan's quota, shorter is pacing
FRESHNESS = re.compile(r"pd|pw|pm|py|\d{4}-\d{2}-\d{2}to\d{4}-\d{2}-\d{2}", re.ASCII)
SAFESEARCH = ("off", "moderate", "strict")
_TAG = re.compile(r"<[^>]{0,80}>")


class Refused(Exception):
    """A search that gets no results, with the HTTP status and the kind the caller can branch on."""

    def __init__(self, status: int, kind: str, text: str, retry_after: float | None = None):
        super().__init__(text)
        self.status, self.kind, self.text, self.retry_after = status, kind, text, retry_after


def http_get(url: str, headers: dict, timeout: float) -> tuple[int, dict, bytes]:
    """One GET. Returns (status, headers with lower-case names, body) for any HTTP answer; raises
    OSError when there was none."""
    request = urllib.request.Request(url, headers=headers)
    deadline = time.monotonic() + timeout
    try:
        with _OPENER.open(request, timeout=timeout) as reply:
            return reply.status, {k.lower(): v for k, v in reply.headers.items()}, _read_bounded(reply, deadline)
    except urllib.error.HTTPError as exc:   # a 429 is the ordinary case here: its body is bounded the same way
        with exc:
            return exc.code, {k.lower(): v for k, v in (exc.headers or {}).items()}, _read_bounded(exc, deadline)


def _read_bounded(reply, deadline: float) -> bytes:
    """The body, within the size cap and the deadline. `read1` returns what has arrived (a plain
    `read(n)` waits for n bytes, so a trickling answer would never reach the deadline check).
    The wait for the response headers is bounded only by the socket timeout of each read."""
    chunks, size = [], 0
    while True:
        if time.monotonic() > deadline:
            raise TimeoutError("timed out")
        chunk = reply.read1(65536)
        if not chunk:
            return b"".join(chunks)
        size += len(chunk)
        if size > MAX_ANSWER_BYTES:
            raise ValueError("answer too large")
        chunks.append(chunk)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would re-send the key header to whatever host it names: it is an error instead."""

    def redirect_request(self, *args, **kwargs):
        return None


# no system proxy either: the key goes to Brave directly or not at all
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def clean_text(value) -> str:
    """Brave marks matches with <strong> and escapes entities; the agent gets plain text."""
    if not isinstance(value, str):
        return ""
    return " ".join(html.unescape(_TAG.sub("", value)).split())


def parse_rate_headers(headers: dict) -> dict:
    """The plan's windows from `x-ratelimit-*`, e.g. policy "1;w=1, 2000;w=2678400", remaining "0, 1999",
    reset "1, 2270470". "short" is the shortest pacing window, "long" the longest window of a day or
    more (the plan's quota); either may be absent. A header that does not parse gives an empty dict,
    never a guess."""
    try:
        policy = [p.strip() for p in headers["x-ratelimit-policy"].split(",")]
        remaining = [int(p) for p in headers["x-ratelimit-remaining"].split(",")]
        reset = [int(p) for p in headers["x-ratelimit-reset"].split(",")]
        windows = []
        for index, part in enumerate(policy):
            limit, window = re.fullmatch(r"(\d+);w=(\d+)", part, re.ASCII).groups()
            windows.append({"limit": int(limit), "window_s": int(window),
                            "remaining": remaining[index], "reset_s": reset[index]})
    except (KeyError, ValueError, AttributeError, IndexError):
        return {}
    windows.sort(key=lambda w: w["window_s"])
    rates = {}
    pacing = [w for w in windows if w["window_s"] < LONG_WINDOW]
    plan = [w for w in windows if w["window_s"] >= LONG_WINDOW]
    if pacing:
        rates["short"] = pacing[0]
    if plan:
        rates["long"] = plan[-1]
    return rates


def read_params(query: dict) -> dict:
    """The search parameters of a request, validated. Raises Refused(400) and names the parameter."""
    def single(name: str, default: str = "") -> str:
        given = query.get(name) or []
        if len(given) > 1:
            raise Refused(400, "bad_request", f"{name} was given more than once")
        return given[0].strip() if given else default

    q = " ".join(single("q").split())
    if any(unicodedata.category(ch) in ("Cc", "Cs") for ch in q):
        raise Refused(400, "bad_request", "q holds a control character")
    # invisible format marks that ride along with pasted text (soft hyphen, byte-order mark, direction
    # marks, zero-width space) are dropped; the two joiners stay, Persian, Hindi and emoji need them
    q = " ".join("".join(ch for ch in q if unicodedata.category(ch) != "Cf" or ch in "\u200c\u200d").split())
    if not q.strip("\u200c\u200d"):
        raise Refused(400, "bad_request", "q (the search text) is missing")
    if len(q) > MAX_QUERY_CHARS or len(q.split(" ")) > MAX_QUERY_WORDS:
        raise Refused(400, "bad_request", f"q is limited to {MAX_QUERY_CHARS} characters and {MAX_QUERY_WORDS} words")
    params = {"q": q}
    for name, low, high, default in (("count", 1, 20, 10), ("offset", 0, 9, 0)):
        raw = single(name, str(default))
        if not re.fullmatch(r"\d{1,2}", raw, re.ASCII) or not low <= int(raw) <= high:
            raise Refused(400, "bad_request", f"{name} must be a whole number from {low} to {high}")
        params[name] = int(raw)
    safesearch = single("safesearch", "moderate").lower()
    if safesearch not in SAFESEARCH:
        raise Refused(400, "bad_request", "safesearch must be off, moderate or strict")
    params["safesearch"] = safesearch
    freshness = single("freshness")
    if freshness:
        if not FRESHNESS.fullmatch(freshness):
            raise Refused(400, "bad_request", "freshness must be pd, pw, pm, py or YYYY-MM-DDtoYYYY-MM-DD")
        if "to" in freshness:
            try:
                start, end = (date.fromisoformat(part) for part in freshness.split("to"))
            except ValueError:
                raise Refused(400, "bad_request", "freshness names a date that does not exist") from None
            if start > end:
                raise Refused(400, "bad_request", "freshness ends before it starts")
        params["freshness"] = freshness
    for name, pattern in (("country", r"[A-Za-z]{2}"), ("search_lang", r"[A-Za-z]{2}(?:-[A-Za-z]{2,4})?")):
        value = single(name)
        if value:
            if not re.fullmatch(pattern, value, re.ASCII):
                raise Refused(400, "bad_request", f"{name} is not a language or country code")
            params[name] = value.upper() if name == "country" else value.lower()   # one spelling, one cache entry
    return params


def shape_row(row) -> dict | None:
    """One of Brave's result rows as the agent gets it, or None for a row that is not a web page."""
    if not isinstance(row, dict):
        return None
    url = row.get("url")
    if not isinstance(url, str) or urlparse(url).scheme not in ("http", "https") or not urlparse(url).hostname:
        return None
    item = {"title": clean_text(row.get("title")), "url": url, "description": clean_text(row.get("description"))}
    if isinstance(row.get("age"), str) and row["age"]:
        item["age"] = clean_text(row["age"])
    if isinstance(row.get("page_age"), str) and row["page_age"]:
        item["date"] = row["page_age"][:10]
    snippets = row.get("extra_snippets")
    extra = [clean_text(s) for s in (snippets if isinstance(snippets, list) else []) if isinstance(s, str)]
    if extra:
        item["extra_snippets"] = extra[:5]
    return item


class Service:
    """Holds the key, takes turns at Brave, remembers recent answers and the plan's remaining quota."""

    def __init__(self, home: Path, brave_key: str, get=http_get, clock=time.monotonic, wall=time.time,
                 sleep=time.sleep):
        self.home, self._key = home, brave_key
        self._key_mark = hashlib.sha256(brave_key.encode()).hexdigest()[:12]   # says "same key", reveals nothing of it
        self._get, self._clock, self._wall, self._sleep = get, clock, wall, sleep
        self._turn = threading.Lock()          # one call to Brave at a time
        self._state = threading.Lock()         # cache, quota and counters
        self._last_call = -1e9
        self._cache: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()
        self.counts = {"searches": 0, "from_cache": 0, "upstream_calls": 0, "refused": 0}
        self.quota = self._load_quota()

    # ---- quota -------------------------------------------------------------------------------------
    def _quota_path(self) -> Path:
        return self.home / "quota.json"

    def _load_quota(self) -> dict:
        try:
            saved = json.loads(self._quota_path().read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(saved, dict) or saved.get("key_mark") != self._key_mark:
            return {}   # another key's month says nothing about this one
        return {name: saved[name] for name in ("limit", "remaining", "resets_at", "seen_at")
                if isinstance(saved.get(name), (int, float)) and not isinstance(saved.get(name), bool)
                and math.isfinite(saved[name]) and saved[name] >= 0}

    def _save_quota(self) -> None:
        path = self._quota_path()
        try:
            descriptor = os.open(str(path) + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "w") as handle:
                json.dump({**self.quota, "key_mark": self._key_mark}, handle)
            os.replace(str(path) + ".tmp", path)
        except OSError as exc:  # the numbers come back with the next answer
            log.warning("quota not saved (%s)", type(exc).__name__)

    def _note_rates(self, headers: dict) -> dict:
        rates = parse_rate_headers(headers)
        long = rates.get("long")
        if long:
            with self._state:
                self.quota = {"limit": long["limit"], "remaining": long["remaining"],
                              "resets_at": int(self._wall()) + long["reset_s"], "seen_at": int(self._wall())}
                self._save_quota()
        return rates

    def quota_view(self) -> dict:
        """What is known about the plan. `remaining` is Brave's own number from the last answer."""
        with self._state:
            view = dict(self.quota)
            counts = dict(self.counts)
        if view.get("resets_at") and view["resets_at"] <= self._wall():
            view = {"limit": view.get("limit"), "remaining": view.get("limit"), "resets_at": None,
                    "seen_at": view.get("seen_at"), "note": "the period has rolled over; not yet confirmed by Brave"}
        view["known"] = "remaining" in view and view["remaining"] is not None
        view["since_start"] = counts
        return view

    def _spent(self, asking: bool = False) -> float | None:
        """Seconds until the plan's period ends when Brave said nothing is left, else None. That word
        is believed for an hour: after it one call goes out again, so a replaced key or a larger plan
        is noticed instead of being refused here until the old period ends."""
        now = self._wall()
        with self._state:
            quota = self.quota
            if quota.get("remaining") != 0 or not quota.get("resets_at"):
                return None
            left = quota["resets_at"] - now
            if left <= 0:
                return None
            age = now - quota.get("seen_at", 0)
            if age > QUOTA_RECHECK or age < 0:
                # `asking`: the caller holds the turn and will call Brave now. That call is the hour's
                # question whatever comes back (a bare 429 or a timeout has no plan header to stamp it)
                if asking:
                    self.quota = {**quota, "seen_at": int(now)}
                return None
            return left

    def _refuse_if_spent(self, asking: bool = False) -> None:
        left = self._spent(asking)
        if left is not None:
            raise Refused(429, "quota", f"this month's Brave quota is used up; it resets in about {left / 86400:.1f} days",
                          retry_after=left)

    def _cached(self, key: tuple) -> dict | None:
        with self._state:
            hit = self._cache.get(key)
            if hit and self._clock() - hit[0] <= CACHE_TTL:
                self._cache.move_to_end(key)
                self.counts["from_cache"] += 1
                return {**hit[1], "cached": True}
        return None

    def _remember(self, key: tuple, answer: dict) -> dict:
        with self._state:
            self._cache[key] = (self._clock(), answer)
            self._cache.move_to_end(key)
            while len(self._cache) > CACHE_MAX:
                self._cache.popitem(last=False)
        return {**answer, "cached": False}

    # ---- search ------------------------------------------------------------------------------------
    def search(self, params: dict) -> dict:
        key = tuple(sorted(params.items()))
        with self._state:
            self.counts["searches"] += 1
        hit = self._cached(key)
        if hit:
            return hit
        try:
            return self._ask_brave(params, key)
        except Refused:
            with self._state:
                self.counts["refused"] += 1
            raise

    def _ask_brave(self, params: dict, key: tuple) -> dict:
        self._refuse_if_spent()
        if not self._turn.acquire(timeout=QUEUE_WAIT):
            raise Refused(429, "busy", "too many searches are waiting; try again in a few seconds", retry_after=QUEUE_WAIT)
        try:
            # while this request waited its turn, another may have fetched the same search or spent the month
            hit = self._cached(key)
            if hit:
                return hit
            self._refuse_if_spent(asking=True)
            for attempt in (1, 2):
                wait = MIN_INTERVAL - (self._clock() - self._last_call)
                if wait > 0:
                    self._sleep(wait)
                self._last_call = self._clock()
                with self._state:
                    self.counts["upstream_calls"] += 1
                try:
                    status, headers, body = self._get(
                        BRAVE_URL + "?" + urlencode(params),
                        {"Accept": "application/json", "X-Subscription-Token": self._key}, UPSTREAM_TIMEOUT)
                except (OSError, ValueError, http.client.HTTPException) as exc:
                    kind = "timeout" if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower() else "upstream"
                    raise Refused(504 if kind == "timeout" else 502, kind,
                                  f"Brave was not reached ({type(exc).__name__})") from None
                rates = self._note_rates(headers)
                if status == 200:
                    return self._remember(key, self._shape(body))
                if status == 429:
                    long, short = rates.get("long") or {}, rates.get("short") or {}
                    if long.get("remaining") == 0:
                        raise Refused(429, "quota", "this month's Brave quota is used up", retry_after=long.get("reset_s"))
                    pause = float(short.get("reset_s") or 1)
                    # retried only when Brave said how long its pacing window is: a 429 without that
                    # would cost two calls a search for as long as it lasts
                    if attempt == 1 and short and pause <= RETRY_WAIT_MAX:
                        self._sleep(pause)
                        continue
                    raise Refused(429, "rate", "Brave is limiting the request rate; try again shortly", retry_after=pause)
                if status in (401, 403):
                    raise Refused(502, "key", f"Brave refused the API key (HTTP {status}); the key on this machine needs replacing")
                if status in (400, 422):
                    raise Refused(400, "bad_request", f"Brave did not accept the search (HTTP {status})")
                raise Refused(502, "upstream", f"Brave answered HTTP {status}")
            raise Refused(429, "rate", "Brave is limiting the request rate; try again shortly")  # pragma: no cover
        finally:
            self._turn.release()

    @staticmethod
    def _shape(body: bytes) -> dict:
        """Brave's answer reduced to what the agent uses. Brave's guess at the caller's city and
        postcode (it reads them off this machine's address) is dropped here."""
        try:
            data = json.loads(body)
            rows = (data.get("web") or {}).get("results") or []
            query = data.get("query") if isinstance(data.get("query"), dict) else {}
        except (ValueError, AttributeError):
            raise Refused(502, "upstream", "Brave's answer was not readable") from None
        results = []
        for row in rows if isinstance(rows, list) else []:
            try:
                item = shape_row(row)
            except (ValueError, TypeError, AttributeError):   # one odd row is left out, the search stands
                continue
            if item:
                results.append(item)
        answer = {"ok": True, "engine": "brave", "results": results, "more": bool(query.get("more_results_available"))}
        if isinstance(query.get("altered"), str) and query["altered"]:
            answer["searched_for"] = clean_text(query["altered"])   # Brave corrected the spelling
        return answer


class QuietServer(ThreadingHTTPServer):
    """The stock server prints a whole traceback to stderr (the log file) for an error outside the
    handler's own try. Its message can carry text the caller chose, so only the type is kept."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        log.error("a request failed outside its handler (%s)", getattr(sys.exc_info()[0], "__name__", "unknown"))


def make_handler(service: Service, key: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "search-service"
        timeout = HANDLER_TIMEOUT

        def _send(self, code: int, body: dict, retry_after: float | None = None) -> None:
            payload = json.dumps(body).encode()   # ASCII with escapes: a lone surrogate in a title cannot break the reply
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            if retry_after:
                self.send_header("Retry-After", str(max(1, int(min(retry_after, 31 * 86400)))))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):  # noqa: N802 - the only verb: this service changes nothing
            try:
                url = urlparse(self.path)
                url.hostname   # an absolute request address with a broken host raises here, before any key check
            except ValueError:
                return self._send(400, {"ok": False, "kind": "bad_request", "text": "the request address is not readable"})
            if url.path == "/health":   # says only that the process answers
                return self._send(200, {"ok": True})
            supplied = self.headers.get("X-Search-Service-Key", "")
            if not key or not hmac.compare_digest(supplied.encode(), key.encode()):
                return self._send(401, {"ok": False, "kind": "unauthorized", "text": "unauthorized"})
            if url.path == "/v1/quota":
                return self._send(200, {"ok": True, **service.quota_view()})
            if url.path != "/v1/search":
                return self._send(404, {"ok": False, "kind": "not_found", "text": "not found"})
            started = time.monotonic()
            try:
                answer = service.search(read_params(parse_qs(url.query, keep_blank_values=True)))
            except Refused as exc:
                log.info("search refused kind=%s status=%d ms=%d", exc.kind, exc.status, (time.monotonic() - started) * 1000)
                return self._send(exc.status, {"ok": False, "kind": exc.kind, "text": exc.text}, exc.retry_after)
            except Exception as exc:  # noqa: BLE001 - say so rather than drop the connection
                log.error("search did not complete (%s)", type(exc).__name__)   # no message: it could carry the text
                return self._send(500, {"ok": False, "kind": "internal",
                                        "text": f"the service hit an internal problem ({type(exc).__name__})"})
            quota = service.quota_view()
            log.info("search ok results=%d cached=%s ms=%d remaining=%s", len(answer["results"]), answer["cached"],
                     (time.monotonic() - started) * 1000, quota.get("remaining"))
            return self._send(200, {**answer, "quota_remaining": quota.get("remaining")})

        def log_message(self, fmt, *args):  # the request line carries the search text: never logged
            return
    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="the tailnet address to bind; never a public one")
    parser.add_argument("--port", type=int, default=8098)
    parser.add_argument("--home", default="~/Data/AI/search-service/data")
    parser.add_argument("--brave-key-file", default="~/Data/AI/.brave_api_key")
    parser.add_argument("--key-file", default="~/Data/AI/.search_service_key")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    home = Path(args.home).expanduser()
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = Path(args.key_file).expanduser().read_text().strip()
    brave_key = Path(args.brave_key_file).expanduser().read_text().strip()
    if not key or not brave_key:
        raise SystemExit("a key file is empty")
    server = QuietServer((args.host, args.port), make_handler(Service(home, brave_key), key))
    log.info("listening on %s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
