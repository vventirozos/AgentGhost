"""§5BB: the guard of conftest that keeps the test run on this computer."""
import asyncio

import pytest


def test_the_search_library_cannot_leave_this_computer():
    """Fails where a search whose stub does not take asks the real engines."""
    http = pytest.importorskip("ddgs.http_client")
    with pytest.raises(RuntimeError, match="tried to reach the internet"):
        http.HttpClient(timeout=2).request("GET", "https://example.org/")


def test_a_download_cannot_leave_this_computer_either():
    creq = pytest.importorskip("curl_cffi.requests")

    async def go():
        async with creq.AsyncSession() as c:
            await c.get("https://example.org/")
    with pytest.raises(RuntimeError, match="tried to reach the internet"):
        asyncio.run(go())
