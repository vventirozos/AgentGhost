"""What several tests of the web page share: a headless Chromium, or a skip where there is none."""
import pytest


@pytest.fixture(scope="module")
def chromium():
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        try:
            b = p.chromium.launch(timeout=120_000)
        except Exception as e:
            if "Executable doesn't exist" in str(e) or "playwright install" in str(e):
                pytest.skip(f"Chromium not installed: {str(e)[:80]}")
            raise
        yield b
        b.close()
