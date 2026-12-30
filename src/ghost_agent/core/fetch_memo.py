"""§4OE-4 — a request remembers what it fetched.

15 % of a research turn's page fetches repeated a URL already read in the
same request, and the only "already pulled" ledger lived behind a tool the
model had to call (§4OD). The memo answers a repeat fetch at dispatch time
with the head of the earlier result, so no Tor round trip, no strike, and
the model sees that it is repeating itself.

§4OG-3 (c): the key was (tool, url) and the body a 2,000-char head — so the
taught navigate → extract_text path got the truncated preview back with
"nothing has changed", and three 22–45 KB pages were never read past 2 KB
(§4OF). Now: the key carries the OPERATION and the extract's selector /
max_chars; a TRUNCATED result is never memoised (the next, fuller read runs);
a DECLARED FAILURE is remembered with its status, so a dead URL is not
re-fetched (4 of 4 probes re-fetched one).

§5AU (C-4): the memo answers only for a SHORT time, and says when the page was
read. It said "nothing has changed" without looking, so a page that changes
could not be watched: "queued" was repeated from memory for the rest of the
request. A page (and a page's failure) is remembered for `PAGE_FRESH_S`, a
search for `SEARCH_FRESH_S`; after that the same call runs again.

Local pages (2026-11-07, req 298833ef): a ``file://`` or loopback page is the
agent's OWN work. The memo answered a re-render of ``index.html`` after an
edit of ``app.js`` with the render from BEFORE the edit ("nothing has
changed"). :func:`forget_local` drops every local entry; the dispatcher calls
it after any call that may have written the workspace or changed a page's
state (`core/request_effects.py`).
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, Optional, Tuple

FETCH_TOOLS = frozenset({"browser", "web_search", "deep_research", "darkweb_search"})
_SEARCH_TOOLS = (FETCH_TOOLS - {"browser"}) | {"darkweb_research"}
_BROWSER_NAV_OPS = frozenset({"navigate", "goto"})
_BROWSER_EXTRACT_OPS = frozenset({"extract_text", "read", "fetch"})
MEMO_HEAD_CHARS = 2000
MEMO_MAX = 200
#: how long a page read (or its failure) answers a repeat of the same call
PAGE_FRESH_S = 60.0
#: and a search: its results do not move within minutes
SEARCH_FRESH_S = 600.0
_TRUNCATED_RE = re.compile(r"LENGTH:\s*\d+\s*\(truncated\)|\[\.\.\. (?:range |output )?capped|\(truncated\)", re.I)
_FAILED = "FAILED"
_RETRY_ONCE = "RETRY_ONCE"
#: the operation of a deep_research that only reads the ``urls`` it was given
_PAGES = "pages"
#: §4UN-web: a SEARCH that failed because the engines refused or could not be
#: reached says nothing about the query — and its own message tells the model
#: "Retry the SAME query once". The memo refused exactly that retry ("ALREADY
#: FAILED … do not fetch it again"). Such a failure is filed under a soft key
#: first; only a SECOND one is the declared failure the memo refuses.
#: §5BD m2: a search that found nothing while some engines refused asks for one more try, too
WEAK_NEGATIVE_MARK = "WEAK negative"
_TRANSIENT_SEARCH_MARKERS = ("failed on TRANSPORT", "Tor proxy is not reachable")

Key = Tuple[str, str, str, str]


class _Kept(str):
    """A remembered text with the moment it was read."""
    at: float                 # monotonic: the age
    clock: str                # the time of day, for the model
    whole: Tuple[str, ...] = ()   # §5BL: a deep_research report as it was, for a repeat after the context was folded
    folded = False            # …and whether it no longer stands whole in the conversation (`forget_folded`)


def fresh_for(key: Key) -> float:
    """How long an entry of this key answers a repeat."""
    return PAGE_FRESH_S if _is_page(key) else SEARCH_FRESH_S


def _is_page(key: Key) -> bool:
    """Is this the read of named pages (the browser, or a deep_research of ``urls`` without a query)?"""
    return key[0] == "browser" or key[2] == _PAGES


def _norm(s: Any) -> str:
    return " ".join(str(s or "").strip().lower().split())


def _norm_url(u: Any) -> str:
    """An address as compared: scheme and host in lower case, the path as written (``/aB`` and ``/ab`` are two
    pages), no closing slash."""
    t = " ".join(str(u or "").split())
    m = re.match(r"[A-Za-z][A-Za-z0-9+.-]*://[^/?#]*", t)
    return ((m.group(0).lower() + t[m.end():]) if m else t).rstrip("/")


def _as_list(v: Any) -> list:
    """A list argument in any of the forms the tools take: a list, one string, a list written as JSON."""
    if isinstance(v, str):
        if v.strip().startswith("["):
            try:
                v = json.loads(v)
            except (ValueError, RecursionError):
                pass
        if isinstance(v, str):
            v = [v]
    return [x for x in v if isinstance(x, str) and x.strip()] if isinstance(v, (list, tuple, set)) else []


def _joined(pairs) -> str:
    """The arguments that are set, by name — an absent one, an empty one and an empty list are the same."""
    return "|".join(f"{k}={v}" for k, v in pairs if v)


def fetch_key(cname: str, args: Dict[str, Any]) -> Optional[Key]:
    """The memo key of a read-only fetch — (tool, url-or-query, op, extra) — or None for anything else. ``extra``
    holds every other argument that changes what is read (§5BD M1: a repeat of the query with other ``urls`` or
    ``extra_queries`` was answered "ALREADY READ", and the page it named was never opened). A navigate and an
    extract_text of one URL are DIFFERENT keys (the extract is the fuller read the schema teaches)."""
    if not isinstance(args, dict) or cname not in FETCH_TOOLS:
        return None
    if cname == "browser":
        op = _norm(args.get("operation") or args.get("op") or args.get("action"))
        url = _norm_url(args.get("url") or args.get("link") or args.get("href"))   # the aliases the tool heals
        if not url or args.get("actions") or args.get("steps") or args.get("sequence"):
            return None
        waits = [(k, _norm(args.get(k))) for k in ("wait_until", "settle_ms")]
        if op in _BROWSER_NAV_OPS:
            return ("browser", url, "navigate", _joined([("nav_text_chars", _norm(args.get("nav_text_chars")))] + waits))
        if op in _BROWSER_EXTRACT_OPS:
            css = args.get("selector") or args.get("css") or args.get("query_selector")
            offset = _norm(args.get("offset"))
            return ("browser", url, "extract", _joined([
                ("selector", " ".join(str(css or "").split())), ("max_chars", _norm(args.get("max_chars"))),
                ("offset", "" if offset == "0" else offset)] + waits))
        return None
    return _search_key(cname, args)


def _search_key(cname: str, args: Dict[str, Any]) -> Optional[Key]:
    """`fetch_key` of a search or research call: the query, and everything else that changes what is read."""
    q = _norm(args.get("query") or args.get("q")) or _norm_url(args.get("url"))
    if cname in ("deep_research", "darkweb_research"):
        urls = sorted({_norm_url(u) for u in _as_list(args.get("urls"))})
        extra = _joined([("question", _norm(args.get("question"))), ("urls", " ".join(urls))])
        if urls and not q:
            return (cname, " ".join(urls), _PAGES, extra)
    elif cname == "darkweb_search":
        more = sorted({_norm(x) for x in _as_list(args.get("extra_queries"))} - {q})
        extra = _joined([("extra_queries", " / ".join(more)), ("max_results", _norm(args.get("max_results")))])
    else:
        extra = ""
    return (cname, q, "", extra) if q else None


def search_target(call: Any, question: bool = True) -> str:
    """What a search or research call asks for, as one text — "" for any other call. ``call`` is the dispatch loop's
    ``name:json(arguments)``. The repeat guards compare this (§5BD): by the query alone, one query with other
    ``urls`` was "this exact call" and was refused. ``question=False`` leaves the question out: the no-progress count
    asks whether the same pages gave the same text again, and a reworded question is no other page."""
    name, _, blob = str(call or "").partition(":")
    if name not in _SEARCH_TOOLS:
        return ""
    try:
        args = json.loads(blob)
    except (ValueError, RecursionError):
        return ""
    if isinstance(args, dict) and not question:
        args = {k: v for k, v in args.items() if k != "question"}
    key = _search_key(name, args) if isinstance(args, dict) else None
    return "|".join(x for x in key[1:] if x) if key else ""


def failed_key(key: Optional[Key]) -> Optional[Key]:
    """The key a declared failure is filed under: a browser page by its URL alone — a 404 is a 404 whatever
    operation asked for it —, a search by everything it asked."""
    if not key:
        return None
    return (key[0], key[1], _FAILED, "" if key[0] == "browser" else key[3])


def is_truncated_result(text: Any) -> bool:
    """The LENGTH line sits in the result HEADER — after the title, the JS
    diagnostics and the image lines, before the page text (reader 2 M3)."""
    t = str(text or "")
    head = re.split(r"\n--- (?:PAGE )?TEXT", t, maxsplit=1)[0][:4000]
    return bool(_TRUNCATED_RE.search(head))


def retry_key(key: Optional[Key]) -> Optional[Key]:
    """§4UN-web: the key a first transient search failure is filed under."""
    if not key:
        return None
    return (key[0], key[1], _RETRY_ONCE, "" if key[0] == "browser" else key[3])


def transient_search_failure(key: Optional[Key], text: Any) -> bool:
    """A search (not a page) that failed on transport or a refusal — the same
    query on fresh circuits can succeed."""
    if not key or key[0] == "browser":
        return False
    t = str(text or "")
    if key[0] == "web_search" and WEAK_NEGATIVE_MARK in t:     # a dark-web cooldown note says "WEAK negative" too
        return True
    return any(m in t for m in _TRANSIENT_SEARCH_MARKERS)


def _pages_read(text: str) -> str:
    """§5BL: the pages a web_search opened itself, for a repeat of it: they stand at the END of its result, so the
    head alone gave the snippets back and left the answer out. Lines as they were; "" when none was read."""
    from ..tools.search import WEB_READ_HEAD, without_read_section
    section = text[len(without_read_section(text)):].strip()
    return f"\n[…]\n\n{section}" if section.startswith(WEB_READ_HEAD) else ""


def remember(memo: Dict[Key, str], key: Optional[Key], text: Any) -> bool:
    """Memoise a SUCCESSFUL, UNTRUNCATED result. Returns True when stored."""
    if not key or memo is None:
        return False
    if is_truncated_result(text):
        return False                            # the next, fuller read must run
    body = " ".join(str(text or "").split())
    if not body:
        return False
    kept = body[:MEMO_HEAD_CHARS]
    if key[0] == "web_search":
        kept += _pages_read(str(text or ""))
    _put(memo, key, kept)
    if key[0] == "deep_research":
        raw, half = str(text or ""), WHOLE_CHARS // 2
        memo[key].whole = (raw,) if len(raw) <= WHOLE_CHARS else (raw[:half], raw[-half:])
    memo.pop(failed_key(key), None)             # a later success clears an earlier failure
    memo.pop(retry_key(key), None)
    return True


#: §4PC: failures that are NOT about the page — a missed selector, the call's
#: own budget, a Chromium launch race, the sandbox daemon — must not file the
#: URL as "already failed, do not fetch again" (live: the tool's own hint said
#: "read the page first without a selector" and the memo then refused that read).
_NOT_PAGE_LEVEL = ("did not match any element", "retry as a fresh call", "TargetClosedError",
                   "SANDBOX INFRA ERROR", "sandbox that runs the browser is unavailable",
                   "exceeded its", "never became clickable", "not found within", "waiting for locator")


def page_level_failure(text: Any) -> bool:
    """True when the failure says something about the PAGE (404, challenge,
    timeout, dead host), not about this call's arguments or the runner."""
    t = str(text or "")
    return not any(m in t for m in _NOT_PAGE_LEVEL)


def remember_failure(memo: Dict[Key, str], key: Optional[Key], text: Any) -> bool:
    """Memoise a DECLARED failure (a 404, a bot challenge, a dead host) by
    its URL, with its status line. Returns True when stored."""
    fk = failed_key(key)
    if not fk or memo is None or not page_level_failure(text):
        return False
    flat = " ".join(str(text or "").split())
    if transient_search_failure(key, text) and retry_key(key) not in memo:
        _put(memo, retry_key(key), flat[:200])  # §4UN-web: the one retry the result asks for runs
        return True
    m = re.search(r"STATUS:\s*([A-Z]+[^-]{0,120})", flat)
    status = (m.group(1).strip() if m else flat[:160]) or "failed"
    _put(memo, fk, status[:200])
    return True


#: hosts whose pages are served from this machine or its sandbox
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]", "host.docker.internal"})
_URL_HOST_RE = re.compile(r"^[a-z][a-z0-9+.-]*://(?:[^@/?#]*@)?(\[[^\]]*\]|[^:/?#]*)")


def is_local_url(url: Any) -> bool:
    """A page the workspace itself serves: ``file:`` URLs, loopback hosts, a
    bare workspace path. Case and a trailing dot on the host do not matter.
    A host is local when it is named so (localhost, *.localhost) or is a
    loopback / unspecified IP in any spelling (review r1 m3: ``[0:…:1]``,
    ``0``; ``127.attacker.com`` is NOT local)."""
    u = _norm(url)
    if not u:
        return False
    if u.startswith("file:") or u.startswith("./") or (u.startswith("/") and not u.startswith("//")):
        return True
    m = _URL_HOST_RE.match(u)
    if not m:
        return False
    host = m.group(1).rstrip(".").strip("[]")
    if host in _LOCAL_HOSTS or host.endswith(".localhost"):
        return True
    import ipaddress
    try:
        ip = ipaddress.ip_address(int(host) if host.isdigit() else host)
    except ValueError:
        # review r2 m3: a browser also reads the short and hex IPv4 forms
        # (127.1, 0x7f000001, 0177.0.0.1) — inet_aton parses them the same way
        if not re.fullmatch(r"[0-9a-fx.]+", host):
            return False
        import socket
        try:
            ip = ipaddress.ip_address(socket.inet_aton(host))
        except (OSError, ValueError):
            return False
    return ip.is_loopback or ip.is_unspecified


def forget_local(memo: Optional[Dict[Key, str]]) -> int:
    """Drop every remembered result (and remembered failure) of a local page.
    Returns how many entries went."""
    if not isinstance(memo, dict):
        return 0
    gone = [k for k in list(memo) if isinstance(k, tuple) and len(k) >= 2
            and k[0] == "browser" and is_local_url(k[1])]
    for k in gone:
        memo.pop(k, None)
    return len(gone)


def _put(memo: Dict[Key, str], key: Key, value: str) -> None:
    if len(memo) >= MEMO_MAX and key not in memo:
        for old in list(memo)[: MEMO_MAX // 4]:
            memo.pop(old, None)
    kept = _Kept(value)
    kept.at, kept.clock = time.monotonic(), time.strftime("%H:%M:%S")
    memo[key] = kept


#: §5BL: the most of a report that is kept whole. The agent cuts the middle out of a result over 80,000 characters
#: at the earliest, so both halves of a longer one stand in its message as they do here
WHOLE_CHARS = 80_000


def forget_folded(memo: Optional[Dict[Key, str]], messages: Any, key: Optional[Key]) -> None:
    """§5BL: is the deep_research report remembered under ``key`` still whole in the conversation? When the context was
    folded, a repeat got its first 2,000 characters for a report the model could no longer read; then
    `repeat_result` gives the whole report again (nothing is searched twice). Looks only when that very call is
    repeated, and only at tool messages long enough to hold the report."""
    if not key or key[0] != "deep_research" or not isinstance(memo, dict) or not getattr(memo.get(key), "whole", ()):
        return
    parts = [" ".join(p.split()) for p in memo[key].whole]
    size = sum(map(len, parts))
    memo[key].folded = not any(
        all(p in flat for p in parts)
        for flat in (" ".join(m["content"].split()) for m in messages or []
                     if isinstance(m, dict) and m.get("role") == "tool" and isinstance(m.get("content"), str)
                     and len(m["content"]) >= size))


def _still_fresh(memo: Dict[Key, str], key: Key) -> bool:
    """Is the entry there and young enough to answer? After an old one the call runs again (`is_refetch`)."""
    return key in memo and time.monotonic() - getattr(memo[key], "at", float("-inf")) < fresh_for(key)


def is_refetch(memo: Optional[Dict[Key, str]], key: Optional[Key]) -> bool:
    """A call that runs only because what is remembered of a page or search got too old (§5AU r2). For the
    turn's brakes it counts as the memory answer it replaces: counted as "the same result again", every page read
    twice in a long research ended the turn."""
    if not key or not isinstance(memo, dict):
        return False
    return (key in memo or failed_key(key) in memo) and repeat_result(memo, key) is None


def _span(seconds: float) -> str:
    return f"{int(seconds)} s" if seconds < 120 else f"{int(seconds // 60)} min"


def repeat_result(memo: Dict[Key, str], key: Optional[Key]) -> Optional[str]:
    """The synthetic result for a repeat, or None when the fetch must run: it is new, or what is
    remembered is too old to stand for the page as it is now."""
    if not key or memo is None:
        return None
    fk = failed_key(key)
    if _still_fresh(memo, fk):
        what = "URL" if _is_page(key) else "search"
        head = ("--- BROWSER RESULT ---\nSTATUS: BLOCKED (already failed this request)\n" if key[0] == "browser"
                else "STATUS: ERROR (already failed this request)\n")        # reader 2 M4: a declared failure, so the URL vouches for nothing
        return (head + f"ALREADY FAILED this request: this exact {what} ({key[1][:120]}) was tried at {memo[fk].clock} and the "
                f"site answered: {memo[fk]}. It was not tried again now; use another source (a different page or a "
                f"search). The same call runs again {_span(fresh_for(key))} after that time.")
    if not _still_fresh(memo, key):
        return None
    what = "page" if _is_page(key) else "search"
    how = f" with the same {key[2]}" if key[0] == "browser" else ""
    kept = memo[key]
    again = (f"The earlier result was shortened in this conversation, so here it is again:\n\n"
             + "\n...[TRUNCATED]...\n".join(kept.whole)) if getattr(kept, "folded", False) else f"From the earlier result:\n\n{kept}"
    return (f"ALREADY READ this request: this exact {what} ({key[1][:120]}){how} was fetched at "
            f"{memo[key].clock}, {int(time.monotonic() - memo[key].at)} s ago, and was NOT looked at again now: it may have "
            f"changed since. The same call runs again {_span(fresh_for(key))} after that time; to watch it for a "
            f"change, wait first. {again}")
