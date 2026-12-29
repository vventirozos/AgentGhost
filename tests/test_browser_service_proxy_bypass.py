"""Regression: the browser must BYPASS the Tor proxy for supervised loopback
services (found live 2026-07-12).

`--proxy-server=socks5://…` routes EVERY http(s) request through SOCKS,
including `http://127.0.0.1:8100`. Tor cannot route loopback, so navigating to
a service the agent itself started died with net::ERR_SOCKS_CONNECTION_FAILED
— breaking the whole "host an app, then drive it with the browser" capability
(Feature 4) under --mandatory-tor. Observed live: the chess-coach service came
up on :8100 and every navigate failed.

The `--host-resolver-rules … EXCLUDE localhost` flag did NOT cover this — it
governs DNS resolution only, never proxy ROUTING. §5BD: the bypass names the exact allowed service ports, in
Chromium's own arguments. Before, it was `<loopback>` through Playwright's `proxy.bypass`, which opened every
loopback port to what the request guard does not see (tests/test_5bd_browser_ports.py runs a real Chromium).
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

import types
import unittest.mock as um
from pathlib import Path

import pytest

from ghost_agent.tools.browser import _runner_script


def _runner_ns():
    """Exec the in-sandbox runner (playwright stubbed) and return its module
    namespace — `_proxy_args` lives INSIDE the runner string
    (that is where it runs), so it is tested there, not by import."""
    fake_api = types.ModuleType("playwright.async_api")
    fake_api.async_playwright = None
    fake_pw = types.ModuleType("playwright")
    fake_pw.async_api = fake_api
    ns = {}
    with um.patch.dict(sys.modules, {"playwright": fake_pw,
                                     "playwright.async_api": fake_api}):
        src = _runner_script().replace(
            'if __name__ == "__main__":', 'if False:')
        exec(compile(src, "browser_runner", "exec"), ns)
    return ns


class TestProxyBypassList:
    def setup_method(self):
        self.args = _runner_ns()["_proxy_args"]

    def test_empty_ports_yields_empty(self):
        # No service running ⇒ no bypass; loopback stays blocked by the proxy
        # AND the SSRF interceptor.
        want = ["--proxy-server=socks5://127.0.0.1:9050", "--proxy-bypass-list=<-loopback>"]
        assert self.args("socks5://127.0.0.1:9050", set()) == want
        assert self.args("socks5://127.0.0.1:9050", None) == want
        assert self.args(None, {8100}) == []

    def test_a_service_bypasses_only_its_own_port(self):
        # The LAST rule that matches wins in Chromium: `<-loopback>` first, or it undoes the ports
        assert self.args("socks5://127.0.0.1:9050", {5056, 5055})[1] == (
            "--proxy-bypass-list=<-loopback>;127.0.0.1:5055;localhost:5055;127.0.0.1:5056;localhost:5056")


class TestRunnerAppliesBypass:
    """Exec the ACTUAL in-sandbox runner string (playwright stubbed) and
    confirm the launch config it builds carries the bypass."""

    def _run_with_context(self, proxy, allowed_ports):
        captured = {}

        # ---- fake playwright that records launch_persistent_context kwargs --
        class _FakeCtx:
            pages = []

            async def route(self, *a, **k):
                pass

            async def new_page(self):
                class _P:
                    def set_default_timeout(self, *a): pass
                    def on(self, *a, **k): pass
                    async def wait_for_timeout(self, *a): pass
                    async def close(self): pass
                return _P()

            async def close(self):
                pass

        class _Chromium:
            async def launch_persistent_context(self, **kw):
                captured.update(kw)
                return _FakeCtx()

        class _PW:
            chromium = _Chromium()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

        fake_api = types.ModuleType("playwright.async_api")
        fake_api.async_playwright = lambda: _PW()
        fake_pw = types.ModuleType("playwright")
        fake_pw.async_api = fake_api

        ns = {}
        with um.patch.dict(sys.modules, {"playwright": fake_pw,
                                         "playwright.async_api": fake_api}):
            src = _runner_script().replace(
                'if __name__ == "__main__":', 'if False:')
            exec(compile(src, "browser_runner", "exec"), ns)
            # ALLOWED_LOCAL_PORTS is module-level in the runner namespace;
            # reset per call so a prior test can't leak ports into this one.
            ns["ALLOWED_LOCAL_PORTS"].clear()
            ns["ALLOWED_LOCAL_PORTS"].update(allowed_ports)
            import asyncio

            async def _op(page):
                return {"ok": True}

            # asyncio.run (fresh loop) — get_event_loop() picks up a closed
            # loop left by an earlier test in the same process.
            asyncio.run(ns["_with_context"]("/tmp/prof", proxy, 1000, _op))
        return captured

    def test_bypass_set_for_allowed_service_port(self):
        cap = self._run_with_context("socks5://127.0.0.1:9050", {8100})
        assert "--proxy-server=socks5://127.0.0.1:9050" in cap["args"]
        assert "--proxy-bypass-list=<-loopback>;127.0.0.1:8100;localhost:8100" in cap["args"]
        assert "proxy" not in cap           # Playwright's option would put `<-loopback>` behind the ports

    def test_no_bypass_when_no_services(self):
        cap = self._run_with_context("socks5://127.0.0.1:9050", set())
        # the proxy is still set (Tor), and nothing bypasses it
        assert "--proxy-server=socks5://127.0.0.1:9050" in cap["args"]
        assert "--proxy-bypass-list=<-loopback>" in cap["args"]

    def test_no_proxy_no_proxy_config(self):
        cap = self._run_with_context(None, {8100})
        assert not [a for a in cap["args"] if a.startswith("--proxy")]           # file:// / no-Tor mode unaffected


class TestSourceIntent:
    # The runner moved out of browser.py into its own module (2026-08-15):
    # it was 1,205 lines of Python held as a STRING, which made a syntax
    # error in it undetectable by py_compile, import, or the test suite.
    # These assertions are about the RUNNER's source, so read the runner.
    SRC = (Path(__file__).resolve().parents[1] / "src" / "ghost_agent"
           / "tools" / "browser_runner.py").read_text()

    def test_stale_comment_corrected(self):
        # The old comment claimed EXCLUDE localhost made services "reachable
        # without routing through Tor" — it doesn't (DNS only). Make sure the
        # corrected note is present.
        assert "governs DNS RESOLUTION only" in self.SRC

    def test_port_enforcement_still_lives_in_the_ssrf_interceptor(self):
        # The second wall: the SSRF interceptor runs on every request it sees, regardless of the proxy.
        ns = _runner_ns()
        ns["ALLOWED_LOCAL_PORTS"].clear()
        ns["ALLOWED_LOCAL_PORTS"].add(8100)
        block = ns["_ssrf_should_block"]
        assert block("http://127.0.0.1:8100/") is False   # allowed service
        assert block("http://127.0.0.1:9051/") is True    # Tor control — blocked
        assert block("http://127.0.0.1:8000/") is True    # agent API — blocked


@pytest.mark.asyncio
async def test_interact_proxy_decision_uses_the_first_dialed_url_not_toplevel():
    """§5 lens A: the Tor-proxy decision must be made against the URL the
    runner ACTUALLY dials first. For `interact`, that is actions[0]'s goto
    target — so a loopback top-level url with a PUBLIC first goto must still
    force the proxy onto the public host, not read the loopback url and skip
    it (a cleartext deanonymization dial)."""
    import json
    from unittest.mock import patch
    from ghost_agent.tools import browser as _b

    seen = {}

    def _spy_resolve(proxy, url):
        seen["url"] = url
        return proxy  # passthrough; we only care WHICH url it judged

    payload = {"final_url": "http://pub.example", "final_title": "t",
               "actions": [], "used_last_url": False}
    stub = _make_sandbox_stub(f"[BROWSER_OK] {json.dumps(payload)}\n") \
        if "_make_sandbox_stub" in globals() else None
    if stub is None:
        import types
        async def _exec(cmd, **kw):
            return (f"[BROWSER_OK] {json.dumps(payload)}\n", 0)
        stub = types.SimpleNamespace(execute=_exec, last_command=None)

    with patch("ghost_agent.utils.egress_guard.resolve_egress_proxy",
               side_effect=_spy_resolve):
        await _b.tool_browser(
            operation="interact",
            url="http://127.0.0.1:8100",                 # loopback top-level
            actions=[{"action": "goto", "url": "http://pub.example/x"}],
            sandbox_dir=Path("/tmp"), sandbox_manager=stub,
        )

    assert seen.get("url") == "http://pub.example/x", (
        f"the proxy decision judged {seen.get('url')!r} (the loopback "
        f"top-level url) instead of the public first-goto — an interact that "
        f"navigates to a public host would launch cleartext")
