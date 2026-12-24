import pytest
import asyncio
from unittest.mock import patch, MagicMock

from src.ghost_agent.tools.registry import TOOL_DEFINITIONS
from src.ghost_agent.tools.search import tool_search_ddgs, tool_deep_research


def _wave_calls() -> int:
    """§4VA: the ddgs calls of one wave — one per circuit of every ddgs engine of the table (§4ZW: one
    each since the yandex row went; the engines search.py fetches itself — Startpage and 4get, two
    circuits each, among them — are switched off in the suite, conftest)."""
    from src.ghost_agent.tools.search import _RACE_ENGINES, _engine_spec
    return sum(_engine_spec(e).circuits for e in _RACE_ENGINES if _engine_spec(e).kind == "ddgs")

def test_registry_descriptions():
    web_search = next((t for t in TOOL_DEFINITIONS if t["function"]["name"] == "web_search"), None)
    deep_research = next((t for t in TOOL_DEFINITIONS if t["function"]["name"] == "deep_research"), None)

    assert web_search is not None
    assert deep_research is not None

    desc_ws = web_search["function"]["description"]
    desc_dr = deep_research["function"]["description"]

    # The descriptions now STEER AWAY from operators: the ddgs scraper
    # backends (DuckDuckGo/Brave/Mojeek) ignore site:/quotes/boolean and
    # return zero results when the model includes them. So the guidance
    # must (a) keep the concise-keyword rule and (b) explicitly forbid
    # search operators rather than recommend them.
    assert "CRITICAL: Keep your queries concise" in desc_ws
    assert "PLAIN KEYWORDS ONLY" in desc_ws
    assert "site:wikipedia.org" not in desc_ws

    assert "CRITICAL: Keep your queries concise" in desc_dr
    assert "PLAIN KEYWORDS ONLY" in desc_dr
    assert "site:wikipedia.org" not in desc_dr

@pytest.mark.asyncio
@patch("ddgs.DDGS")
@patch("src.ghost_agent.tools.search.importlib.util.find_spec")
async def test_tool_search_ddgs_params(mock_find_spec, mock_ddgs):
    mock_find_spec.return_value = True
    
    mock_ddgs_instance = MagicMock()
    mock_ddgs.return_value.__enter__.return_value = mock_ddgs_instance
    mock_ddgs_instance.text.return_value = [{"title": "Test", "body": "Body", "href": "http://test.com"}]

    result = await tool_search_ddgs("test param query", None)

    # Audit fix #9: bumped DDGS request from max_results=10 to 20 (we
    # still keep only the top 8 valid results after junk-domain filtering;
    # over-fetching gives the filter more material to work with).
    # Tor-race fix (2026-07-08): one single-engine call per engine, each on
    # its own circuit — every call must use the race params and an engine
    # from the race set.
    from src.ghost_agent.tools.search import _RACE_ENGINES
    assert mock_ddgs_instance.text.call_count >= 1
    for call in mock_ddgs_instance.text.call_args_list:
        assert call.args[0] == "test param query"
        assert call.kwargs["max_results"] == 20
        assert call.kwargs["region"] == "wt-wt"
        assert call.kwargs["safesearch"] == "moderate"
        assert call.kwargs["backend"] in _RACE_ENGINES
    assert "1. Test" in result

@pytest.mark.asyncio
@patch("ddgs.DDGS")
@patch("src.ghost_agent.tools.search.helper_fetch_url_content")
@patch("src.ghost_agent.tools.search.importlib.util.find_spec")
async def test_tool_deep_research_params_and_sorting(mock_find_spec, mock_fetch, mock_ddgs):
    mock_find_spec.return_value = True
    mock_fetch.return_value = "Mocked content"
    
    mock_ddgs_instance = MagicMock()
    mock_ddgs.return_value.__enter__.return_value = mock_ddgs_instance
    
    mock_ddgs_instance.text.return_value = [
        {"href": "https://www.forbes.com/article"}, # Junk (Skipped)
        {"href": "https://www.tiktok.com/video"}, # Junk (Skipped)
        {"href": "https://en.wikipedia.org/wiki/Test"}, # Valid 1
        {"href": "https://developer.mozilla.org/en-US/"}, # Valid 2
        {"href": "https://random-news-site.com/blog"}, # Valid 3
        {"href": "https://github.com/test/test"}, # Valid 4
        {"href": "https://stackoverflow.com/questions/123"}, # Valid 5 (Dropped, only top 4)
        {"href": "https://normal-site.com/info"} # Valid 6 (Dropped)
    ]

    result = await tool_deep_research("test query", False, None)

    from src.ghost_agent.tools.search import _RACE_ENGINES
    assert mock_ddgs_instance.text.call_count >= 1
    for call in mock_ddgs_instance.text.call_args_list:
        assert call.args[0] == "test query"
        assert call.kwargs["max_results"] == 15
        assert call.kwargs["backend"] in _RACE_ENGINES

    # Junk domains should be filtered out
    assert "https://www.forbes.com" not in result
    assert "tiktok.com" not in result
    
    # The first 4 valid domains should be included
    assert "https://en.wikipedia.org/wiki/Test" in result
    assert "https://developer.mozilla.org/en-US/" in result
    assert "https://random-news-site.com/blog" in result
    assert "https://github.com/test/test" in result
    
    # 5th and 6th valid domains should be dropped because max is 4
    assert "stackoverflow.com" in result
    assert "normal-site.com/info" in result

@pytest.mark.asyncio
@patch("ddgs.DDGS")
@patch("src.ghost_agent.tools.search.importlib.util.find_spec")
async def test_tool_search_ddgs_empty_list_triggers_tor_cycle(mock_find_spec, mock_ddgs):
    mock_find_spec.return_value = True
    
    mock_ddgs_instance = MagicMock()
    mock_ddgs.return_value.__enter__.return_value = mock_ddgs_instance
    mock_ddgs_instance.text.return_value = [] # Empty list — every engine strikes out

    # Empty results across the board: every engine in every wave comes back
    # empty (no winner, no early cancel), then query reformulation kicks in.
    # Final tally: (2 primary waves + 2 reformulation waves) × the full race
    # set, then the ZERO-results message. The module-level result cache is
    # cleared first so a same-string success cached by an earlier test can't
    # short-circuit this path.
    from src.ghost_agent.tools.search import _RACE_ENGINES, _SEARCH_CACHE
    _SEARCH_CACHE.clear()
    result = await tool_search_ddgs("test query", None)

    assert "ZERO results" in result
    from src.ghost_agent.tools.search import reformulate_keeping_meaning   # §4UN-web
    assert mock_ddgs_instance.text.call_count == (2 + len(reformulate_keeping_meaning("test query"))) * _wave_calls()


@pytest.mark.asyncio
@patch("ddgs.DDGS")
@patch("src.ghost_agent.tools.search.importlib.util.find_spec")
async def test_tool_deep_research_empty_list_triggers_tor_cycle(mock_find_spec, mock_ddgs):
    mock_find_spec.return_value = True
    
    mock_ddgs_instance = MagicMock()
    mock_ddgs.return_value.__enter__.return_value = mock_ddgs_instance
    mock_ddgs_instance.text.return_value = [] # Empty list to trigger error
    
    result = await tool_deep_research("test query", False, None)

    # Ensure it reaches the final failure block and the deep research fails gracefully.
    # deep_research runs 2 racing waves, then (§4PD) one wave per
    # reformulation, every engine on its own circuit.
    from src.ghost_agent.tools.search import _RACE_ENGINES, _reformulate_query
    assert "CRITICAL ERROR: Deep Research search phase failed" in result
    assert mock_ddgs_instance.text.call_count == (2 + len(_reformulate_query("test query"))) * _wave_calls()


@pytest.mark.asyncio
@patch("src.ghost_agent.tools.search.pretty_log")
@patch("ddgs.DDGS")
@patch("src.ghost_agent.tools.search.importlib.util.find_spec")
async def test_tool_search_ddgs_exception_logging(mock_find_spec, mock_ddgs, mock_pretty_log):
    mock_find_spec.return_value = True
    
    mock_ddgs_instance = MagicMock()
    mock_ddgs_instance.__enter__.return_value = mock_ddgs_instance
    mock_ddgs_instance.text.side_effect = Exception("Simulated Search Crash")
    mock_ddgs.return_value = mock_ddgs_instance

    await tool_search_ddgs("test params", None)

    # (2 primary waves + 2 reformulation waves) × the full race set
    from src.ghost_agent.tools.search import _RACE_ENGINES, reformulate_keeping_meaning   # §4UN-web
    assert mock_ddgs_instance.text.call_count == (2 + len(reformulate_keeping_meaning("test params"))) * _wave_calls()

    # The per-wave failure log aggregates every engine's error string.
    logs = [call.args[1] for call in mock_pretty_log.call_args_list]
    assert any("Simulated Search Crash" in l for l in logs)

@pytest.mark.asyncio
@patch("src.ghost_agent.tools.search.pretty_log")
@patch("ddgs.DDGS")
@patch("src.ghost_agent.tools.search.importlib.util.find_spec")
async def test_tool_deep_research_exception_logging(mock_find_spec, mock_ddgs, mock_pretty_log):
    mock_find_spec.return_value = True
    
    mock_ddgs_instance = MagicMock()
    mock_ddgs_instance.__enter__.return_value = mock_ddgs_instance
    mock_ddgs_instance.text.side_effect = Exception("Simulated DR Crash")
    mock_ddgs.return_value = mock_ddgs_instance

    result = await tool_deep_research("test params", False, None)

    from src.ghost_agent.tools.search import _RACE_ENGINES, _reformulate_query
    assert mock_ddgs_instance.text.call_count == (2 + len(_reformulate_query("test params"))) * _wave_calls()
    assert "CRITICAL ERROR: Deep Research search phase failed" in result

    # Verify the exception string surfaced in the per-wave failure log
    logs = [call.args[1] for call in mock_pretty_log.call_args_list]
    assert any("Simulated DR Crash" in l for l in logs)

from src.ghost_agent.utils.helpers import request_new_tor_identity

@patch("src.ghost_agent.utils.helpers.socket.socket")
@patch("src.ghost_agent.utils.helpers.platform.system")
@patch("src.ghost_agent.utils.helpers.subprocess.run")
def test_request_new_tor_identity_fallback_mac(mock_subprocess_run, mock_platform_system, mock_socket):
    # Setup socket to raise an exception (simulating connection refused)
    mock_socket_instance = MagicMock()
    mock_socket_instance.__enter__.return_value = mock_socket_instance
    mock_socket_instance.connect.side_effect = ConnectionRefusedError("[Errno 61] Connection refused")
    mock_socket.return_value = mock_socket_instance
    
    # Setup platform to simulate macOS
    mock_platform_system.return_value = "Darwin"
    
    # Run the function
    success, msg = request_new_tor_identity()
    
    # Assert socket connection was attempted
    mock_socket_instance.connect.assert_called_once_with(("127.0.0.1", 9051))
    
    # Assert the fallback bounces the SUPERVISING LAUNCHD JOB, not brew.
    #
    # Changed 2026-08-21: this used to assert `brew services restart tor`.
    # On this host tor is supervised by the system LaunchDaemon
    # `com.local.tor` — a label chosen precisely because Homebrew reinstalls
    # a RIVAL job under its own. The brew call therefore created a second tor
    # job that could not bind :9050 and sat in `error` state (observed live),
    # did NOT restart the running tor, and returned True regardless. The
    # label is overridable via GHOST_TOR_SERVICE_LABEL.
    mock_subprocess_run.assert_called_once_with(
        ["launchctl", "kickstart", "-k", "system/com.local.tor"],
        check=True, capture_output=True, timeout=30,
    )

    # Assert success response
    assert success is True
    assert "launchctl kickstart" in msg
    assert "brew" not in msg

@patch("src.ghost_agent.utils.helpers.socket.socket")
@patch("src.ghost_agent.utils.helpers.platform.system")
@patch("src.ghost_agent.utils.helpers.subprocess.run")
def test_request_new_tor_identity_fallback_linux(mock_subprocess_run, mock_platform_system, mock_socket):
    # Setup socket to raise an exception (simulating connection refused)
    mock_socket_instance = MagicMock()
    mock_socket_instance.__enter__.return_value = mock_socket_instance
    mock_socket_instance.connect.side_effect = ConnectionRefusedError("[Errno 111] Connection refused")
    mock_socket.return_value = mock_socket_instance
    
    # Setup platform to simulate Linux
    mock_platform_system.return_value = "Linux"
    
    # Run the function
    success, msg = request_new_tor_identity()
    
    # Assert socket connection was attempted
    mock_socket_instance.connect.assert_called_once_with(("127.0.0.1", 9051))
    
    # Assert fallback systemctl command was called
    mock_subprocess_run.assert_called_once_with(
        ["sudo", "-n", "systemctl", "restart", "tor"],
        check=True, capture_output=True, timeout=30,
    )
    
    # Assert success response
    assert success is True
    assert "via systemctl restart" in msg

@patch("src.ghost_agent.utils.helpers.socket.socket")
@patch("src.ghost_agent.utils.helpers.platform.system")
@patch("src.ghost_agent.utils.helpers.subprocess.run")
def test_request_new_tor_identity_fallback_failure(mock_subprocess_run, mock_platform_system, mock_socket):
    # Setup socket to raise an exception (simulating connection refused)
    mock_socket_instance = MagicMock()
    mock_socket_instance.__enter__.return_value = mock_socket_instance
    mock_socket_instance.connect.side_effect = ConnectionRefusedError("[Errno 61] Connection refused")
    mock_socket.return_value = mock_socket_instance
    
    # Setup platform to simulate macOS
    mock_platform_system.return_value = "Darwin"
    
    # Setup subprocess to fail
    import subprocess
    # 2026-08-21: the fallback bounces the supervising LaunchDaemon
    # (com.local.tor) instead of `brew services restart tor` — see
    # test_request_new_tor_identity_fallback_mac for why.
    mock_subprocess_run.side_effect = subprocess.CalledProcessError(
        1, ["launchctl", "kickstart", "-k", "system/com.local.tor"])

    # Run the function
    success, msg = request_new_tor_identity()
    
    # Assert socket connection was attempted
    mock_socket_instance.connect.assert_called_once_with(("127.0.0.1", 9051))
    
    # Assert the fallback targeted the launchd job, not Homebrew
    mock_subprocess_run.assert_called_once_with(
        ["launchctl", "kickstart", "-k", "system/com.local.tor"],
        check=True, capture_output=True, timeout=30,
    )

    # Assert failure response
    assert success is False
    assert "Service restart also failed" in msg


@patch("src.ghost_agent.utils.helpers.socket.socket")
@patch("src.ghost_agent.utils.helpers.platform.system")
@patch("src.ghost_agent.utils.helpers.subprocess.run")
def test_request_new_tor_identity_reports_failure_honestly(
    mock_subprocess_run, mock_platform_system, mock_socket
):
    """A failed service restart must return False, never a fabricated success.

    The pre-2026-08-21 macOS path returned True whenever the `brew` call did
    not raise — including on this host, where it restarted a DIFFERENT (and
    non-functional) tor job than the one actually serving :9050. Callers had
    no way to distinguish a real rotation from a no-op, which is strictly
    worse than a reported failure: the live rotation path (per-circuit SOCKS
    isolation) does not need this function at all.
    """
    mock_socket_instance = MagicMock()
    mock_socket_instance.__enter__.return_value = mock_socket_instance
    mock_socket_instance.connect.side_effect = ConnectionRefusedError("refused")
    mock_socket.return_value = mock_socket_instance
    mock_platform_system.return_value = "Darwin"
    # Restarting a SYSTEM daemon needs root; the agent runs unprivileged.
    mock_subprocess_run.side_effect = PermissionError("Operation not permitted")

    success, msg = request_new_tor_identity()

    assert success is False, "must not claim an identity renewal that did not happen"
    assert "Operation not permitted" in msg
    assert "brew" not in msg
