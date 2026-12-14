"""§4WK: the search service (Brave API behind the tailnet). Each test names a world where it would fail.
All data is fictional. The service module is loaded from interface/search-service with its real code,
under its own module name: interface/ibkr-service also has a `service.py`."""
import importlib.util
import json
import logging
import socket
import stat
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

_PATH = Path(__file__).resolve().parents[1] / "interface" / "search-service" / "service.py"
_spec = importlib.util.spec_from_file_location("search_service_app", _PATH)
svc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(svc)

BRAVE_KEY = "BSA-fictional-key-000"
SERVICE_KEY = "fictional-service-key"
RATE_OK = {"x-ratelimit-policy": "1;w=1, 2000;w=2678400", "x-ratelimit-remaining": "0, 1500",
           "x-ratelimit-reset": "1, 86400"}


def brave_body(rows=None, **query):
    rows = rows if rows is not None else [
        {"title": "Tides &amp; <strong>harmonics</strong>", "url": "https://tides.example/predict",
         "description": "How <strong>tides</strong> are   predicted.", "age": "2 days ago",
         "page_age": "2026-12-03T10:00:00"},
        {"title": "Second", "url": "https://two.example/", "description": "Another page."},
    ]
    return json.dumps({"type": "search", "web": {"results": rows},
                       "query": {"original": "x", "city": "Springfield", "postal_code": "00000",
                                 "state": "ZZ", "more_results_available": True, **query}}).encode()


class Upstream:
    """Stands in for Brave: answers from a script, records every call."""

    def __init__(self, *answers):
        self.answers = list(answers) or [(200, RATE_OK, brave_body())]
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append((url, headers))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def make(tmp_path, upstream=None, clock=None):
    clock = clock or Clock()
    upstream = upstream or Upstream()
    service = svc.Service(tmp_path, BRAVE_KEY, get=upstream, clock=clock, wall=clock, sleep=clock.sleep)
    return service, upstream, clock


def params(q="how are tides predicted", **more):
    return svc.read_params({"q": [q], **{k: [str(v)] for k, v in more.items()}})


# ---- the answer ---------------------------------------------------------------------------------------
def test_results_are_plain_text_without_brave_markup(tmp_path):
    """Fails if the agent would read `<strong>` tags or `&amp;` in titles and snippets."""
    service, _, _ = make(tmp_path)
    first = service.search(params())["results"][0]
    assert first["title"] == "Tides & harmonics"
    assert first["description"] == "How tides are predicted."
    assert first["age"] == "2 days ago" and first["date"] == "2026-12-03"


def test_the_location_brave_guessed_is_not_passed_on(tmp_path):
    """Fails if the city or postcode Brave reads off the service machine's address reached the agent."""
    service, _, _ = make(tmp_path)
    text = json.dumps(service.search(params()))
    assert "Springfield" not in text and "00000" not in text and "postal" not in text


def test_a_row_without_a_web_address_is_left_out(tmp_path):
    """Fails if a `javascript:` link or a row with no URL were offered as a page to open."""
    rows = [{"title": "bad", "url": "javascript:alert(1)", "description": "x"},
            {"title": "none", "description": "x"}, "not a row",
            {"title": "good", "url": "https://ok.example/", "description": "x"}]
    service, _, _ = make(tmp_path, Upstream((200, RATE_OK, brave_body(rows))))
    assert [r["title"] for r in service.search(params())["results"]] == ["good"]


def test_a_corrected_spelling_is_reported(tmp_path):
    """Fails if Brave searched for different words than asked and the answer did not say so."""
    service, _, _ = make(tmp_path, Upstream((200, RATE_OK, brave_body(altered="tides predicted"))))
    answer = service.search(params("tidse predicted"))
    assert answer["searched_for"] == "tides predicted" and answer["more"] is True


def test_the_key_goes_to_brave_in_the_header_and_the_search_in_the_url(tmp_path):
    """Fails if the key were sent as a URL parameter (URLs get logged along the way) or not at all."""
    service, upstream, _ = make(tmp_path)
    service.search(params(count=5, freshness="pw"))
    url, headers = upstream.calls[0]
    sent = parse_qs(urlparse(url).query)
    assert url.startswith(svc.BRAVE_URL + "?") and BRAVE_KEY not in url
    assert headers["X-Subscription-Token"] == BRAVE_KEY
    assert sent["q"] == ["how are tides predicted"] and sent["count"] == ["5"] and sent["freshness"] == ["pw"]


# ---- what a request may ask ---------------------------------------------------------------------------
@pytest.mark.parametrize("query, named", [
    ({}, "q"), ({"q": ["  "]}, "q"), ({"q": ["a"], "count": ["0"]}, "count"), ({"q": ["a"], "count": ["21"]}, "count"),
    ({"q": ["a"], "count": ["1e1"]}, "count"), ({"q": ["a"], "offset": ["10"]}, "offset"),
    ({"q": ["a", "b"]}, "q"), ({"q": ["a"], "freshness": ["lately"]}, "freshness"),
    ({"q": ["a"], "safesearch": ["none"]}, "safesearch"), ({"q": ["a"], "country": ["usa"]}, "country"),
    ({"q": ["x" * 401]}, "q"), ({"q": [" ".join(["w"] * 51)]}, "q"),
])
def test_a_request_brave_would_reject_is_refused_here_and_names_the_parameter(query, named):
    """Fails if a malformed request spent a call of the monthly quota to learn it was malformed."""
    with pytest.raises(svc.Refused) as refused:
        svc.read_params(query)
    assert refused.value.status == 400 and refused.value.kind == "bad_request" and named in refused.value.text


def test_defaults_and_a_date_range_are_accepted():
    """Fails if the plain request (only the text) or an explicit date range stopped working."""
    assert svc.read_params({"q": ["  two   words "]}) == {"q": "two words", "count": 10, "offset": 0, "safesearch": "moderate"}
    assert params(freshness="2026-01-01to2026-06-30")["freshness"] == "2026-01-01to2026-06-30"


# ---- quota and pacing ---------------------------------------------------------------------------------
def test_the_same_search_twice_costs_one_call(tmp_path):
    """Fails if a repeated search inside 15 minutes spent quota again."""
    service, upstream, clock = make(tmp_path)
    first, second = service.search(params()), service.search(params())
    assert (first["cached"], second["cached"]) == (False, True) and len(upstream.calls) == 1
    assert second["results"] == first["results"]
    clock.now += svc.CACHE_TTL + 1
    assert service.search(params())["cached"] is False and len(upstream.calls) == 2


def test_a_different_count_is_a_different_search(tmp_path):
    """Fails if a request for 20 results were answered from a cached 5."""
    service, upstream, _ = make(tmp_path)
    service.search(params(count=5))
    assert service.search(params(count=20))["cached"] is False and len(upstream.calls) == 2


def test_calls_to_brave_are_spaced_to_the_plan(tmp_path):
    """Fails if two searches in a row reached Brave inside the one-per-second window (a certain 429)."""
    service, _, clock = make(tmp_path)
    service.search(params("one"))
    clock.now += 0.2
    service.search(params("two"))
    assert clock.slept and abs(clock.slept[-1] - (svc.MIN_INTERVAL - 0.2)) < 1e-6


def test_a_short_rate_limit_is_waited_out_once(tmp_path):
    """Fails if a one-second 429 were handed to the agent as a failed search."""
    limited = (429, {**RATE_OK, "x-ratelimit-remaining": "0, 1499"}, b"{}")
    service, upstream, _ = make(tmp_path, Upstream(limited, (200, RATE_OK, brave_body())))
    assert service.search(params())["ok"] is True and len(upstream.calls) == 2


def test_a_rate_limit_that_persists_is_reported_not_looped(tmp_path):
    """Fails if a standing 429 made the service call Brave again and again."""
    limited = (429, {**RATE_OK, "x-ratelimit-remaining": "0, 1499"}, b"{}")
    service, upstream, _ = make(tmp_path, Upstream(limited))
    with pytest.raises(svc.Refused) as refused:
        service.search(params())
    assert refused.value.kind == "rate" and refused.value.status == 429 and len(upstream.calls) == 2


def test_a_spent_month_is_refused_without_calling_brave_until_it_resets(tmp_path):
    """Fails if, with the month's quota gone, every search still went out to collect another 429,
    or if the refusal outlived the reset."""
    spent = {"x-ratelimit-policy": "1;w=1, 2000;w=2678400", "x-ratelimit-remaining": "1, 0", "x-ratelimit-reset": "1, 3600"}
    service, upstream, clock = make(tmp_path, Upstream((429, spent, b"{}"), (200, RATE_OK, brave_body())))
    with pytest.raises(svc.Refused) as refused:
        service.search(params("one"))
    assert refused.value.kind == "quota" and len(upstream.calls) == 1
    with pytest.raises(svc.Refused) as again:
        service.search(params("two"))
    assert again.value.kind == "quota" and again.value.retry_after > 0 and len(upstream.calls) == 1
    clock.now += 3601
    assert service.search(params("two"))["ok"] is True and len(upstream.calls) == 2


def test_the_remaining_quota_survives_a_restart_and_holds_no_search_text(tmp_path):
    """Fails if a restart forgot that the month is spent, or if the file kept what was searched."""
    service, _, _ = make(tmp_path)
    service.search(params("a very private question"))
    saved = tmp_path / "quota.json"
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600 and "private" not in saved.read_text()
    assert [p.name for p in tmp_path.iterdir()] == ["quota.json"]
    reborn, _, _ = make(tmp_path)
    assert reborn.quota_view()["remaining"] == 1500 and reborn.quota_view()["limit"] == 2000


def test_rate_headers_are_read_by_window_and_never_guessed():
    """Fails if the per-second window were taken for the month (remaining 0 → a false "quota spent")."""
    rates = svc.parse_rate_headers(RATE_OK)
    assert rates["long"] == {"limit": 2000, "window_s": 2678400, "remaining": 1500, "reset_s": 86400}
    assert rates["short"]["limit"] == 1 and rates["short"]["remaining"] == 0
    assert svc.parse_rate_headers({"x-ratelimit-policy": "nonsense", "x-ratelimit-remaining": "1", "x-ratelimit-reset": "1"}) == {}
    assert svc.parse_rate_headers({}) == {}


def test_a_search_does_not_wait_forever_behind_others(tmp_path, monkeypatch):
    """Fails if a request queued behind a stuck call hung instead of being told the service is busy."""
    monkeypatch.setattr(svc, "QUEUE_WAIT", 0.05)
    service, upstream, _ = make(tmp_path)
    service._turn.acquire()
    try:
        with pytest.raises(svc.Refused) as refused:
            service.search(params())
    finally:
        service._turn.release()
    assert refused.value.kind == "busy" and not upstream.calls


# ---- failures -----------------------------------------------------------------------------------------
def test_a_refused_key_says_the_key_needs_replacing(tmp_path):
    """Fails if a revoked key looked like "no results" or like a passing network fault."""
    service, _, _ = make(tmp_path, Upstream((401, {}, b"{}")))
    with pytest.raises(svc.Refused) as refused:
        service.search(params())
    assert refused.value.kind == "key" and BRAVE_KEY not in refused.value.text


def test_an_unreachable_brave_is_reported_without_the_url_or_key(tmp_path):
    """Fails if a network error's message (which can carry the URL with the search text) reached the caller."""
    error = urllib.error.URLError("https://api.search.brave.com/?q=secret+words refused")
    service, _, _ = make(tmp_path, Upstream(error))
    with pytest.raises(svc.Refused) as refused:
        service.search(params("secret words"))
    assert refused.value.kind == "upstream" and refused.value.status == 502
    assert "secret" not in refused.value.text and BRAVE_KEY not in refused.value.text


def test_a_timeout_and_an_unreadable_answer_are_told_apart(tmp_path):
    """Fails if a slow Brave and a broken answer gave the agent the same word to act on."""
    service, _, _ = make(tmp_path, Upstream(TimeoutError("timed out")))
    with pytest.raises(svc.Refused) as slow:
        service.search(params())
    assert (slow.value.kind, slow.value.status) == ("timeout", 504)
    service, _, _ = make(tmp_path, Upstream((200, RATE_OK, b"<html>not json")))
    with pytest.raises(svc.Refused) as broken:
        service.search(params())
    assert broken.value.kind == "upstream"


def test_a_failed_search_is_not_remembered(tmp_path):
    """Fails if a failure were cached and the same search kept failing for 15 minutes."""
    service, upstream, _ = make(tmp_path, Upstream((500, {}, b""), (200, RATE_OK, brave_body())))
    with pytest.raises(svc.Refused):
        service.search(params())
    assert service.search(params())["cached"] is False and len(upstream.calls) == 2


# ---- over HTTP ----------------------------------------------------------------------------------------
@pytest.fixture
def served(tmp_path):
    service, upstream, clock = make(tmp_path)
    server = svc.QuietServer(("127.0.0.1", 0), svc.make_handler(service, SERVICE_KEY))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", service, upstream
    server.shutdown()
    server.server_close()


def fetch(url, key=None):
    request = urllib.request.Request(url, headers={"X-Search-Service-Key": key} if key else {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=5) as reply:
            return reply.status, dict(reply.headers), json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), json.loads(exc.read())


def test_search_and_quota_need_the_service_key(served):
    """Fails if anyone on the tailnet could spend the Brave quota or read it without the key."""
    base, _, upstream = served
    for path in ("/v1/search?q=tides", "/v1/quota", "/v1/other"):
        assert fetch(base + path)[0] == 401 and fetch(base + path, "wrong")[0] == 401
    assert not upstream.calls


def test_health_answers_without_a_key_and_says_nothing_else(served):
    """Fails if the open health route leaked the quota or any count."""
    base, _, _ = served
    status, _, body = fetch(base + "/health")
    assert (status, body) == (200, {"ok": True})


def test_a_search_over_http_returns_results_and_the_remaining_quota(served):
    """Fails if the route, the key check or the JSON shape the agent will read were broken."""
    base, _, _ = served
    status, _, body = fetch(base + "/v1/search?q=how+are+tides+predicted&count=5", SERVICE_KEY)
    assert status == 200 and body["ok"] is True and body["engine"] == "brave" and body["cached"] is False
    assert body["results"][0]["url"] == "https://tides.example/predict" and body["quota_remaining"] == 1500
    assert fetch(base + "/v1/quota", SERVICE_KEY)[2]["since_start"]["upstream_calls"] == 1


def test_a_bad_request_and_an_unknown_route_answer_in_the_same_shape(served):
    """Fails if an error came back as HTML or without the `kind` the agent branches on."""
    base, _, upstream = served
    status, _, body = fetch(base + "/v1/search?count=5", SERVICE_KEY)
    assert (status, body["ok"], body["kind"]) == (400, False, "bad_request")
    assert fetch(base + "/v1/nothing", SERVICE_KEY)[2]["kind"] == "not_found" and not upstream.calls


def test_a_spent_quota_over_http_carries_retry_after(served):
    """Fails if the agent could not tell when to try again."""
    base, service, _ = served
    service.quota = {"limit": 2000, "remaining": 0, "resets_at": service._wall() + 7200, "seen_at": 0}
    status, headers, body = fetch(base + "/v1/search?q=tides", SERVICE_KEY)
    assert status == 429 and body["kind"] == "quota" and int(headers["Retry-After"]) >= 7000


def raw_request(base, request_line):
    host, port = urlparse(base).hostname, urlparse(base).port
    with socket.create_connection((host, port), timeout=5) as conn:
        conn.sendall(request_line.encode() + b"\r\nHost: x\r\nConnection: close\r\n\r\n")
        conn.settimeout(5)
        data = b""
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
    return data.decode(errors="replace")


def test_the_log_never_holds_the_search_text_or_a_key(served, caplog, capfd):
    """Fails if what was searched, or either key, were written to the service log. The log file is
    the process's stderr as well as its log records: the stock server prints each request line there."""
    base, service, _ = served
    with caplog.at_level(logging.DEBUG):
        fetch(base + "/v1/search?q=zebra+crossing+history", SERVICE_KEY)
        fetch(base + "/v1/search?q=zebra+crossing+history", "wrong-key-attempt")
        fetch(base + "/v1/search?q=" + "x" * 500, SERVICE_KEY)
        raw_request(base, "GET http://[zebra-closed]/v1/search?q=zebra HTTP/1.1")
        raw_request(base, "GET /v1/search?q=zebra crossing HTTP/1.1")
    assert "search ok results=2" in caplog.text
    written = caplog.text + "".join(capfd.readouterr())
    for secret in ("zebra", "crossing", SERVICE_KEY, BRAVE_KEY, "wrong-key-attempt", "xxxxx", "Traceback"):
        assert secret not in written


def test_an_internal_fault_is_logged_by_type_only(served, caplog, capfd, monkeypatch):
    """Fails if an unexpected error's message, which can quote the search, reached the log or the caller."""
    base, service, _ = served

    def broken(params):
        raise RuntimeError("could not handle zebra crossing")
    monkeypatch.setattr(service, "search", broken)
    with caplog.at_level(logging.DEBUG):
        status, _, body = fetch(base + "/v1/search?q=zebra+crossing", SERVICE_KEY)
    assert status == 500 and body["kind"] == "internal" and "RuntimeError" in body["text"]
    assert "zebra" not in json.dumps(body) + caplog.text + "".join(capfd.readouterr())
    assert "RuntimeError" in caplog.text


def test_a_broken_request_address_gets_an_answer_not_a_dropped_connection(served):
    """Fails if a request line with an unreadable host crashed the handler before the key check."""
    base, _, upstream = served
    reply = raw_request(base, "GET http://[zebra-closed]/v1/search HTTP/1.1")
    assert reply.startswith("HTTP/1.0 400") and '"kind": "bad_request"' in reply and "zebra" not in reply
    assert not upstream.calls


def test_an_empty_service_key_opens_nothing(tmp_path):
    """Fails if a service started with an empty key file accepted a request that sends no key."""
    service, upstream, _ = make(tmp_path)
    server = svc.QuietServer(("127.0.0.1", 0), svc.make_handler(service, ""))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert fetch(base + "/v1/search?q=tides")[0] == 401 and fetch(base + "/v1/search?q=tides", "")[0] == 401
    finally:
        server.shutdown()
        server.server_close()
    assert not upstream.calls


# ---- found by review (§4WK round 1) -------------------------------------------------------------------
SPENT = {"x-ratelimit-policy": "1;w=1, 2000;w=2678400", "x-ratelimit-remaining": "1, 0", "x-ratelimit-reset": "1, 2000000"}


def test_a_spent_month_is_asked_again_after_an_hour(tmp_path):
    """Fails if a replaced key or a larger plan stayed refused here until the OLD period ended (23 days)."""
    service, upstream, clock = make(tmp_path, Upstream((429, SPENT, b"{}"), (200, RATE_OK, brave_body())))
    with pytest.raises(svc.Refused):
        service.search(params("one"))
    clock.now += svc.QUOTA_RECHECK - 60
    with pytest.raises(svc.Refused) as early:
        service.search(params("two"))
    assert early.value.kind == "quota" and len(upstream.calls) == 1
    clock.now += 120
    assert service.search(params("two"))["ok"] is True and len(upstream.calls) == 2
    assert service.quota_view()["remaining"] == 1500


def test_a_restart_with_a_new_key_is_not_held_by_an_old_spent_month(tmp_path):
    """Fails if a service restarted hours later (the key-replacement path) refused without asking Brave."""
    old, _, clock = make(tmp_path, Upstream((429, SPENT, b"{}")))
    with pytest.raises(svc.Refused):
        old.search(params())
    later = Clock()
    later.now = clock.now + 2 * svc.QUOTA_RECHECK
    reborn, upstream, _ = make(tmp_path, clock=later)
    assert reborn.search(params())["ok"] is True and len(upstream.calls) == 1


def test_one_odd_row_does_not_fail_the_search(tmp_path):
    """Fails if a single unparseable address or a wrongly typed field in Brave's answer turned the whole
    search into an internal error (and each retry into another spent call)."""
    rows = [{"title": "bad host", "url": "http://[bad/", "description": "x"},
            {"title": "odd snippets", "url": "https://ok.example/a", "description": "x", "extra_snippets": 5},
            {"title": "no host", "url": "https:///path", "description": "x"},
            {"title": 7, "url": "https://ok.example/b", "description": None, "age": 3, "extra_snippets": ["<b>more</b>", 4]}]
    service, upstream, _ = make(tmp_path, Upstream((200, RATE_OK, brave_body(rows))))
    results = service.search(params())["results"]
    assert [r["url"] for r in results] == ["https://ok.example/a", "https://ok.example/b"]
    assert results[1] == {"title": "", "url": "https://ok.example/b", "description": "", "extra_snippets": ["more"]}
    assert service.search(params())["cached"] is True and len(upstream.calls) == 1


def test_a_search_that_waited_behind_the_same_search_is_served_from_its_answer(tmp_path):
    """Fails if two identical searches arriving together each spent a call."""
    service, upstream, _ = make(tmp_path)
    p = params()
    key = tuple(sorted(p.items()))
    out = {}
    service._turn.acquire()
    worker = threading.Thread(target=lambda: out.update(answer=service.search(p)))
    worker.start()
    service._remember(key, svc.Service._shape(brave_body()))   # what the request ahead of it fetched
    service._turn.release()
    worker.join(5)
    assert out["answer"]["cached"] is True and not upstream.calls


def test_a_search_that_waited_while_the_month_ran_out_is_not_sent(tmp_path):
    """Fails if searches queued behind the month's last call all went out to collect a 429 each."""
    service, upstream, clock = make(tmp_path)
    out = {}

    def run():
        try:
            service.search(params())
        except svc.Refused as refused:
            out["kind"] = refused.kind
    service._turn.acquire()
    worker = threading.Thread(target=run)
    worker.start()
    service.quota = {"limit": 2000, "remaining": 0, "resets_at": clock.now + 5000, "seen_at": clock.now}
    service._turn.release()
    worker.join(5)
    assert out == {"kind": "quota"} and not upstream.calls


def test_a_plan_with_only_a_per_second_window_is_never_read_as_a_spent_month(tmp_path):
    """Fails if a header carrying just the pacing window made the service announce the month is used up."""
    pacing_only = {"x-ratelimit-policy": "1;w=1", "x-ratelimit-remaining": "0", "x-ratelimit-reset": "1"}
    assert svc.parse_rate_headers(pacing_only) == {"short": {"limit": 1, "window_s": 1, "remaining": 0, "reset_s": 1}}
    service, _, _ = make(tmp_path, Upstream((200, pacing_only, brave_body())))
    service.search(params("one"))
    assert service.search(params("two"))["ok"] is True and not (tmp_path / "quota.json").exists()
    limited, upstream, _ = make(tmp_path, Upstream((429, pacing_only, b"{}")))
    with pytest.raises(svc.Refused) as refused:
        limited.search(params())
    assert refused.value.kind == "rate"


def test_with_several_windows_the_shortest_paces_and_the_longest_is_the_plan():
    """Fails if a per-minute window listed first were used for pacing, or a daily one as the month."""
    several = {"x-ratelimit-policy": "50;w=60, 100;w=86400, 1;w=1, 2000;w=2678400",
               "x-ratelimit-remaining": "49, 99, 0, 1500", "x-ratelimit-reset": "60, 4000, 1, 86400"}
    rates = svc.parse_rate_headers(several)
    assert rates["short"]["window_s"] == 1 and rates["long"]["window_s"] == 2678400


def test_a_fault_outside_the_handlers_own_checks_leaves_no_traceback(served, caplog, capfd, monkeypatch):
    """Fails if an error the handler does not catch printed a traceback, with its message, to the log file."""
    base, service, _ = served

    def broken():
        raise RuntimeError("zebra crossing in the message")
    monkeypatch.setattr(service, "quota_view", broken)
    with caplog.at_level(logging.DEBUG):
        try:
            fetch(base + "/v1/quota", SERVICE_KEY)
        except Exception:   # the connection drops: what matters is what was written
            pass
    written = caplog.text + "".join(capfd.readouterr())
    assert "RuntimeError" in written and "zebra" not in written and "Traceback" not in written


def test_the_windows_are_told_apart_by_length_not_by_order():
    """Fails if Brave listing the month first swapped the two windows."""
    month_first = {"x-ratelimit-policy": "2000;w=2678400, 1;w=1", "x-ratelimit-remaining": "1500, 0", "x-ratelimit-reset": "86400, 1"}
    assert svc.parse_rate_headers(month_first) == svc.parse_rate_headers(RATE_OK)


def test_the_short_limit_is_waited_for_as_long_as_brave_says(tmp_path):
    """Fails if the retry went out at once, into the same closed window."""
    limited = (429, {**RATE_OK, "x-ratelimit-remaining": "0, 1499", "x-ratelimit-reset": "2, 86400"}, b"{}")
    service, _, clock = make(tmp_path, Upstream(limited, (200, RATE_OK, brave_body())))
    service.search(params())
    assert 2.0 in clock.slept


def test_a_rate_limit_without_headers_costs_one_call_not_two(tmp_path):
    """Fails if a bare 429 were retried blind on every search for as long as it lasted."""
    service, upstream, _ = make(tmp_path, Upstream((429, {}, b"")))
    for word in ("one", "two", "three"):
        with pytest.raises(svc.Refused) as refused:
            service.search(params(word))
        assert refused.value.kind == "rate"
    assert len(upstream.calls) == 3


def test_refusals_say_when_to_come_back(tmp_path, monkeypatch):
    """Fails if a spent month or a full queue gave the agent no time to wait."""
    service, _, _ = make(tmp_path, Upstream((429, SPENT, b"{}")))
    with pytest.raises(svc.Refused) as spent:
        service.search(params())
    assert spent.value.kind == "quota" and spent.value.retry_after == 2000000
    monkeypatch.setattr(svc, "QUEUE_WAIT", 0.05)
    service, _, _ = make(tmp_path / "b")
    service._turn.acquire()
    with pytest.raises(svc.Refused) as busy:
        service.search(params())
    service._turn.release()
    assert busy.value.kind == "busy" and busy.value.retry_after == 0.05


def test_a_cut_connection_is_an_upstream_fault(tmp_path):
    """Fails if an answer cut short mid-body were reported as the service's own internal error."""
    import http.client
    service, _, _ = make(tmp_path, Upstream(http.client.IncompleteRead(b"par")))
    with pytest.raises(svc.Refused) as refused:
        service.search(params())
    assert (refused.value.kind, refused.value.status) == ("upstream", 502)
    assert service.quota_view()["since_start"]["refused"] == 1


@pytest.mark.parametrize("content", ['{"remaining": 0, "resets_at": "soon"}', '{"remaining": true, "resets_at": 9e18, "limit": null}',
                                     "[1, 2]", "not json", '{"remaining": 0, "resets_at": [], "seen_at": {}}'])
def test_a_damaged_quota_file_is_ignored_not_fatal(tmp_path, content):
    """Fails if a hand-edited or half-written quota file made every search and the quota route crash."""
    (tmp_path / "quota.json").write_text(content)
    service, upstream, _ = make(tmp_path)
    service.quota_view()
    assert service.search(params())["ok"] is True and len(upstream.calls) == 1


@pytest.mark.parametrize("query, named", [
    ({"q": ["a\x00b"]}, "q"), ({"q": ["esc\x1bape"]}, "q"), ({"q": ["lone\ud83dsurrogate"]}, "q"), ({"q": ["\u200b"]}, "q"),
    ({"q": ["\u200d\u200c \ufeff"]}, "q"),
    ({"q": ["a"], "count": ["\u0665"]}, "count"), ({"q": ["a"], "freshness": ["9999-99-99to0000-00-00"]}, "freshness"),
    ({"q": ["a"], "freshness": ["2026-06-30to2026-01-01"]}, "freshness"),
])
def test_text_brave_cannot_search_and_dates_that_do_not_exist_are_refused(query, named):
    """Fails if control characters, digits of another script or an impossible date range spent a call."""
    with pytest.raises(svc.Refused) as refused:
        svc.read_params(query)
    assert refused.value.kind == "bad_request" and named in refused.value.text


def test_non_english_text_is_still_a_search():
    """Fails if the control-character check also refused ordinary letters of other scripts."""
    assert svc.read_params({"q": ["καιρός Αθήνα"]})["q"] == "καιρός Αθήνα"
    assert svc.read_params({"q": ["天気 東京"]})["q"] == "天気 東京"


def test_a_country_or_language_in_another_case_is_the_same_search(tmp_path):
    """Fails if `us` and `US` were cached apart and cost two calls."""
    service, upstream, _ = make(tmp_path)
    service.search(params(country="us", search_lang="EN"))
    assert service.search(params(country="US", search_lang="en"))["cached"] is True and len(upstream.calls) == 1
    assert parse_qs(urlparse(upstream.calls[0][0]).query)["country"] == ["US"]


# ---- the real fetch -----------------------------------------------------------------------------------
def _one_shot_server(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_the_key_header_does_not_follow_a_redirect(monkeypatch):
    """Fails if a redirect from the search address carried the Brave key to another host."""
    from http.server import BaseHTTPRequestHandler
    seen = []

    class Target(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append(self.headers.get("X-Subscription-Token"))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass
    target, target_url = _one_shot_server(Target)

    class Redirector(Target):
        def do_GET(self):  # noqa: N802
            self.send_response(302)
            self.send_header("Location", target_url + "/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()
    redirector, redirect_url = _one_shot_server(Redirector)
    # a proxy setting must not be used either. The opener is built when the module loads, so the
    # setting has to be there first: a fresh copy of the module is loaded under it.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    spec = importlib.util.spec_from_file_location("search_service_app_proxied", _PATH)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    try:
        status, _, _ = fresh.http_get(redirect_url + "/res", {"X-Subscription-Token": BRAVE_KEY}, 5)
    finally:
        for server in (target, redirector):
            server.shutdown()
            server.server_close()
    assert status == 302 and seen == []


def test_an_endless_answer_is_cut_off(monkeypatch):
    """Fails if an oversized answer were read whole into memory while every other search waited."""
    from http.server import BaseHTTPRequestHandler

    class Big(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.end_headers()
            try:
                for _ in range(64):
                    self.wfile.write(b"x" * 65536)
            except OSError:
                pass

        def log_message(self, *args):
            pass
    monkeypatch.setattr(svc, "MAX_ANSWER_BYTES", 200_000)
    server, url = _one_shot_server(Big)
    try:
        with pytest.raises(ValueError):
            svc.http_get(url + "/", {}, 5)
    finally:
        server.shutdown()
        server.server_close()


# ---- found by review (§4WK round 2) -------------------------------------------------------------------
def test_invisible_marks_from_pasted_text_are_dropped_and_joiners_kept():
    """Fails if text copied from a web page (soft hyphen, byte-order mark, direction mark, zero-width
    space) were refused, or if Persian, Hindi and emoji lost the joiners they are written with."""
    assert svc.read_params({"q": ["\ufeffco\u00adoperate zero\u200bwidth \u05e9\u05dc\u05d5\u05dd\u200f"]})["q"] == "cooperate zerowidth \u05e9\u05dc\u05d5\u05dd"
    for text in ("\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645", "\U0001f468\u200d\U0001f469\u200d\U0001f467 family", "\u0915\u094d\u200d\u0937"):
        assert svc.read_params({"q": [text]})["q"] == text


def test_a_character_this_python_does_not_know_yet_is_still_searched():
    """Fails if a new emoji or a private-use character were refused because of the Unicode tables of
    whichever Python the service machine runs."""
    assert svc.read_params({"q": ["melting \U0001fae0 face \ue000"]})["q"] == "melting \U0001fae0 face \ue000"


def test_a_title_with_a_broken_character_still_reaches_the_caller(served):
    """Fails if one lone surrogate in a result dropped the connection, for 15 minutes from the cache."""
    base, service, upstream = served
    upstream.answers = [(200, RATE_OK, json.dumps({"web": {"results": [
        {"title": "x\ud83dy", "url": "https://ok.example/", "description": "fine"}]}, "query": {}}).encode())]
    for _ in range(2):
        status, _, body = fetch(base + "/v1/search?q=broken+title", SERVICE_KEY)
        assert status == 200 and body["results"][0]["url"] == "https://ok.example/"


def test_the_hourly_question_is_asked_once_even_when_its_answer_says_nothing(tmp_path):
    """Fails if, after the hour, a bare 429 or a timeout left the old stamp in place and every later
    search went out to Brave again."""
    service, upstream, clock = make(tmp_path, Upstream((429, SPENT, b"{}"), (429, {}, b""), TimeoutError("timed out")))
    with pytest.raises(svc.Refused):
        service.search(params("one"))
    clock.now += svc.QUOTA_RECHECK + 60
    with pytest.raises(svc.Refused) as bare:
        service.search(params("two"))
    assert bare.value.kind == "rate" and len(upstream.calls) == 2
    for word in ("three", "four", "five"):
        with pytest.raises(svc.Refused) as held:
            service.search(params(word))
        assert held.value.kind == "quota"
    assert len(upstream.calls) == 2


def test_another_keys_spent_month_is_not_inherited(tmp_path):
    """Fails if a quota file written under the old key (even one re-saved by the old process a moment
    before the restart) made the new key refuse without asking Brave."""
    old, _, clock = make(tmp_path, Upstream((429, SPENT, b"{}")))
    with pytest.raises(svc.Refused):
        old.search(params())
    assert "key_mark" in (tmp_path / "quota.json").read_text() and BRAVE_KEY not in (tmp_path / "quota.json").read_text()
    upstream = Upstream()
    fresh = svc.Service(tmp_path, "BSA-another-fictional-key", get=upstream, clock=clock, wall=clock, sleep=clock.sleep)
    assert fresh.quota_view()["known"] is False
    assert fresh.search(params())["ok"] is True and len(upstream.calls) == 1
    same = svc.Service(tmp_path, "BSA-another-fictional-key", get=Upstream(), clock=clock, wall=clock, sleep=clock.sleep)
    assert same.quota_view()["remaining"] == 1500


def _quota_file(tmp_path, body: dict):
    import hashlib
    (tmp_path / "quota.json").write_text(json.dumps({**body, "key_mark": hashlib.sha256(BRAVE_KEY.encode()).hexdigest()[:12]}))


@pytest.mark.parametrize("body", [
    {"remaining": 0, "resets_at": float("inf"), "seen_at": float("inf")}, {"remaining": 0, "resets_at": 1e400, "seen_at": 1e400},
    {"remaining": False, "resets_at": 9e9, "seen_at": 1000}, {"remaining": -0.0, "resets_at": 9e9, "seen_at": 9e9},
    {"remaining": 0, "resets_at": 9e9, "seen_at": -5}, {"remaining": 0, "resets_at": "9e9", "seen_at": 1000},
])
def test_no_content_of_the_quota_file_can_refuse_forever(tmp_path, body):
    """Fails if a damaged or hand-edited file (infinite times, a stamp in the future, `false` for zero)
    left the service refusing every search with no way to ask Brave again."""
    _quota_file(tmp_path, body)
    service, upstream, clock = make(tmp_path)
    json.dumps(service.quota_view(), allow_nan=False)
    clock.now += svc.QUOTA_RECHECK + 1
    assert service.search(params())["ok"] is True and len(upstream.calls) == 1


def test_a_stamp_from_a_clock_that_was_ahead_is_not_believed(tmp_path):
    """Fails if a spent mark dated in the future (the clock was set back) put off the hourly question."""
    _quota_file(tmp_path, {"limit": 2000, "remaining": 0, "resets_at": 500000, "seen_at": 90000})
    service, upstream, _ = make(tmp_path)          # the clock reads 1000
    assert service.search(params())["ok"] is True and len(upstream.calls) == 1


def test_a_valid_spent_file_is_still_believed_and_unknown_fields_are_not_kept(tmp_path):
    """Fails if the checks above also threw away an honest "month spent", or kept a stray field."""
    _quota_file(tmp_path, {"limit": 2000, "remaining": 0, "resets_at": 500000, "seen_at": 900, "note": "zebra", "extra": 5})
    service, upstream, _ = make(tmp_path)
    assert sorted(service.quota) == ["limit", "remaining", "resets_at", "seen_at"]
    with pytest.raises(svc.Refused) as refused:
        service.search(params())
    assert refused.value.kind == "quota" and not upstream.calls


def test_a_minute_window_is_pacing_not_the_plan(tmp_path):
    """Fails if the longest of two short windows were read as the month ("1;w=1, 50;w=60" at 0 left)."""
    minute = {"x-ratelimit-policy": "1;w=1, 50;w=60", "x-ratelimit-remaining": "0, 0", "x-ratelimit-reset": "1, 40"}
    assert "long" not in svc.parse_rate_headers(minute)
    service, _, _ = make(tmp_path, Upstream((429, minute, b"{}")))
    with pytest.raises(svc.Refused) as refused:
        service.search(params())
    assert refused.value.kind == "rate" and not (tmp_path / "quota.json").exists()


def test_a_long_pacing_wait_is_reported_not_slept(tmp_path):
    """Fails if a 3-second window were waited out while every other search queued behind it."""
    slow = (429, {**RATE_OK, "x-ratelimit-remaining": "0, 1499", "x-ratelimit-reset": "3, 86400"}, b"{}")
    service, upstream, clock = make(tmp_path, Upstream(slow))
    with pytest.raises(svc.Refused) as refused:
        service.search(params())
    assert refused.value.kind == "rate" and refused.value.retry_after == 3 and len(upstream.calls) == 1
    assert 3.0 not in clock.slept


def test_a_spent_month_is_refused_at_once_not_after_queueing(tmp_path, monkeypatch):
    """Fails if a search that cannot be sent anyway waited for its turn first and was told "busy"."""
    monkeypatch.setattr(svc, "QUEUE_WAIT", 0.05)
    service, _, clock = make(tmp_path)
    service.quota = {"limit": 2000, "remaining": 0, "resets_at": clock.now + 5000, "seen_at": clock.now}
    service._turn.acquire()
    try:
        with pytest.raises(svc.Refused) as refused:
            service.search(params())
    finally:
        service._turn.release()
    assert refused.value.kind == "quota"


def test_the_counters_add_up(tmp_path):
    """Fails if a cached answer were counted twice or a refusal not at all."""
    service, _, _ = make(tmp_path, Upstream((200, RATE_OK, brave_body()), (200, RATE_OK, brave_body()), (500, {}, b"")))
    service.search(params("one"))
    service.search(params("one"))
    service.search(params("two"))
    with pytest.raises(svc.Refused):
        service.search(params("three"))
    assert service.quota_view()["since_start"] == {"searches": 4, "from_cache": 1, "upstream_calls": 3, "refused": 1}


def test_a_trickling_answer_is_cut_at_the_deadline():
    """Fails if an answer arriving a few bytes at a time held the one turn at Brave past the timeout,
    for a good answer or for a 429."""
    from http.server import BaseHTTPRequestHandler

    class Trickle(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(429 if "limited" in self.path else 200)
            self.end_headers()
            try:
                for _ in range(40):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.25)
            except OSError:
                pass

        def log_message(self, *args):
            pass
    server, url = _one_shot_server(Trickle)
    try:
        for path in ("/ok", "/limited"):
            started = time.monotonic()
            with pytest.raises(TimeoutError):
                svc.http_get(url + path, {}, 1.0)
            assert time.monotonic() - started < 4
    finally:
        server.shutdown()
        server.server_close()


def test_a_silent_peer_is_dropped(tmp_path, monkeypatch):
    """Fails if a connection that sends nothing kept a thread of the service for good."""
    monkeypatch.setattr(svc, "HANDLER_TIMEOUT", 0.5)
    service, _, _ = make(tmp_path)
    server = svc.QuietServer(("127.0.0.1", 0), svc.make_handler(service, SERVICE_KEY))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        with socket.create_connection(server.server_address, timeout=5) as conn:
            conn.settimeout(4)
            assert conn.recv(1) == b""        # closed by the service, not by this test's own timeout
    finally:
        server.shutdown()
        server.server_close()


def test_retry_after_is_a_number_a_client_can_use(served):
    """Fails if a reset time far in the future produced a header no client can parse."""
    base, service, _ = served
    service.quota = {"limit": 2000, "remaining": 0, "resets_at": service._wall() + 9e15, "seen_at": service._wall()}
    status, headers, body = fetch(base + "/v1/search?q=tides", SERVICE_KEY)
    assert status == 429 and body["kind"] == "quota" and int(headers["Retry-After"]) == 31 * 86400


def test_false_in_the_quota_file_is_not_zero_remaining(tmp_path):
    """Fails if `"remaining": false` (which equals 0 in Python) were read as a spent month."""
    _quota_file(tmp_path, {"limit": 2000, "remaining": False, "resets_at": 500000, "seen_at": 900})
    service, upstream, _ = make(tmp_path)
    assert service.search(params())["ok"] is True and len(upstream.calls) == 1
