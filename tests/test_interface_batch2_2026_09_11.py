"""Web client batch 2 (2026-09-11) — review items A9–A12 and B13/B14.

  1. The locked-phone recovery path (`reconcileFromSession`) goes through
     the SAME LCS reconcile as the sessions module — one authority in
     app.js — instead of a raw length compare + wholesale adopt.
  2. Session identity is per tab (sessionStorage first) and local history
     is keyed per session; the legacy flat key migrates once; stale
     per-session keys are pruned against the rail; other tabs' saves
     refresh the rail.
  3. The markdown fallback keeps line breaks; a full localStorage quota
     slims the stored copy (no data: URIs, newest 200) and says so once
     instead of silently dropping every later save.
  4. mermaid / chart.js / papaparse load on first use; marked + DOMPurify
     are deferred; /static is gzipped and carries a Cache-Control keyed on
     `?v=`; the chat stream is NOT gzipped.

Behavioural tests are executed under node (a DOM/storage shim) or against
the FastAPI app; each names the world in which it fails.
"""

import asyncio
import re
import sys
from pathlib import Path

import pytest

from tests.helpers import eval_js, extract_js_function, strip_js_comments

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import interface.server as server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

_STATIC = _ROOT / "interface" / "static"
AUTH = {"X-Ghost-Key": server.GHOST_API_KEY}


@pytest.fixture(scope="module")
def app_js() -> str:
    return (_STATIC / "dash/shared.js").read_text(encoding="utf-8")


# A Map-backed Web Storage shim; `quotaAt` makes setItem throw like a full
# browser once a value is longer than that many characters.
_STORAGE_SHIM = """
function _mkStorage(quotaAt) {
    const m = new Map();
    return {
        getItem: (k) => m.has(k) ? m.get(k) : null,
        setItem(k, v) {
            if (quotaAt && String(v).length > quotaAt) {
                const e = new Error('quota'); e.name = 'QuotaExceededError'; throw e;
            }
            m.set(k, String(v));
        },
        removeItem: (k) => { m.delete(k); },
        key: (i) => [...m.keys()][i] ?? null,
        get length() { return m.size; },
        _dump: () => Object.fromEntries(m),
    };
}
globalThis.localStorage = _mkStorage(0);
globalThis.sessionStorage = _mkStorage(0);
globalThis.window = { __ghostSessionId: undefined };
"""


def _helpers(app_js, *names):
    return "".join(extract_js_function(app_js, n) for n in names)


def _consts(app_js):
    """The safeStorage object + the two key constants, as source."""
    i = app_js.index("const safeStorage = {")
    j = app_js.index("};", i) + 2
    k = app_js.index("const SESSION_ID_KEY")
    l = app_js.index("\n", app_js.index("const HISTORY_KEY"))
    return app_js[i:j] + "\n" + app_js[k:l] + "\n"


# ═══════════════════════════════════════════════════════════════════════════
# 1. The recovery path reconciles
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# 2. Per-tab identity, per-session history keys
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# 3. Markdown fallback + quota handling
# ═══════════════════════════════════════════════════════════════════════════

class TestFallbackAndQuota:
    def test_markdown_fallback_keeps_line_breaks(self, app_js):
        """FAILS pre-fix: the escaped text came back bare, so every reply
        collapsed into one paragraph whenever the sanitizer failed to load."""
        fn = extract_js_function(app_js, "renderMarkdown")
        out = eval_js("globalThis.window = {};\n" + fn, "renderMarkdown('a <b>\\nc & d')")
        assert out == "<p>a &lt;b&gt;<br>c &amp; d</p>"


    def _quota_run(self, app_js, quota_at, toasts="[]"):
        src = (_STORAGE_SHIM.replace("_mkStorage(0);\nglobalThis.sessionStorage", f"_mkStorage({quota_at});\nglobalThis.sessionStorage")
               + _consts(app_js)
               + _helpers(app_js, "storedSessionId", "_historyKey", "_slimHistoryForStorage",
                          "_isQuotaError", "_toast", "saveChatState"))
        return eval_js(src + f"""
const LOCAL_HISTORY_MAX = 2;
const activeFace = {{}};      // 2026-09-11: saveChatState also feeds the conversation form
let _quotaWarned = false;
const toasts = {toasts};
window.__ghostWorkspace = {{ toast: (m) => toasts.push(m) }};
let chatHistory = [{{role:'user', content:'first'}}, {{role:'user', content:'second'}}, {{role:'user', content:'third'}}];
""", """(() => {
            const a = saveChatState(); const b = saveChatState();
            return { a, b, toasts, stored: JSON.parse(localStorage.getItem('ghost_chat_history') || 'null') };
        })()""")


# ═══════════════════════════════════════════════════════════════════════════
# 4. Load weight
# ═══════════════════════════════════════════════════════════════════════════


class TestStaticDelivery:
    def test_static_assets_are_gzipped(self):
        r = TestClient(server.app).get("/static/key.js?v=test", headers={"Accept-Encoding": "gzip"})
        assert r.status_code == 200
        assert r.headers.get("content-encoding") == "gzip"

    def test_versioned_assets_are_immutable_unversioned_revalidate(self):
        c = TestClient(server.app)
        v = c.get("/static/vendor/marked.min.js?v=6.0")
        assert v.headers["cache-control"] == server.STATIC_IMMUTABLE_CACHE_CONTROL
        own = c.get("/static/key.js?v=6.0")      # ours: a forgotten bump must not pin old code for a year (§5CB)
        assert own.headers["cache-control"] == server.STATIC_REVALIDATE_CACHE_CONTROL
        plain = c.get("/static/vendor/marked.min.js")
        assert plain.headers["cache-control"] == server.STATIC_REVALIDATE_CACHE_CONTROL
        empty_v = c.get("/static/vendor/marked.min.js?v=")
        assert empty_v.headers["cache-control"] == server.STATIC_REVALIDATE_CACHE_CONTROL

    def test_etag_revalidation_still_works(self):
        c = TestClient(server.app)
        first = c.get("/static/key.js")
        r = c.get("/static/key.js", headers={"If-None-Match": first.headers["etag"]})
        assert r.status_code == 304

    def test_the_chat_stream_is_not_gzipped(self):
        """A compressor would buffer SSE chunks; Starlette excludes
        text/event-stream by default — pinned, not trusted."""
        tid = "batch2-gzip"
        server.active_chat_tasks[tid] = {
            "buffer": [b"data: {}\n\n" * 200], "buffer_size": 2000, "done": True,
            "error": None, "truncated": False, "new_data_event": asyncio.Event(),
        }
        try:
            with TestClient(server.app).stream(
                    "GET", f"/api/chat/resume/{tid}",
                    headers={**AUTH, "Accept-Encoding": "gzip"}) as r:
                assert r.status_code == 200
                assert "content-encoding" not in r.headers
                body = b"".join(r.iter_bytes())
            assert body.startswith(b"data: {}")
        finally:
            server.active_chat_tasks.pop(tid, None)

    def test_gzip_minimum_leaves_tiny_responses_alone(self):
        assert server.GZIP_MINIMUM_SIZE >= 512


