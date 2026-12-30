"""§5BK — the nginx config of the static image, run by a real nginx (skipped where there is none, like the Mac)."""
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.skipif(not shutil.which("nginx"), reason="needs nginx (not on the development Mac)")
def test_the_static_image_serves_an_app_with_its_own_routes(tmp_path):
    """Fails where /orders/7 of a single-page app answers 404, a missing script answers a page, or a browser may keep an
    old script after a deploy."""
    www = tmp_path / "www"
    (www / "js").mkdir(parents=True)
    (www / "index.html").write_text("SPA")
    (www / "js" / "app.js").write_text("code")
    (www / ".env").write_text("x")
    with socket.socket() as k:
        k.bind(("127.0.0.1", 0))
        port = k.getsockname()[1]
    conf = (ROOT / "interface/ghost-labs/images/static/default.conf").read_text().replace("8080", f"127.0.0.1:{port}") \
        .replace("root /app", f"root {www}")
    (tmp_path / "n.conf").write_text(f"error_log {tmp_path}/e.log; pid {tmp_path}/p; events {{}} http {{ access_log off;\n{conf}\n}}")
    p = subprocess.Popen(["nginx", "-c", str(tmp_path / "n.conf"), "-g", "daemon off;"])

    def get(path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
                return r.status, r.read().decode(), r.headers.get("Cache-Control")
        except urllib.error.HTTPError as e:
            return e.code, "", None
    try:
        for _ in range(50):
            try:
                get("/")
                break
            except OSError:
                time.sleep(0.1)
        assert get("/orders/7") == (200, "SPA", "no-cache") and get("/js/app.js") == (200, "code", "no-cache")
        assert [get(x)[0] for x in ("/js/old.js", "/orders/x.css", "/.env", "/.git/config")] == [404] * 4
        (www / "index.html").unlink()
        assert get("/orders/7")[0] == 404
    finally:
        p.terminate()
        p.wait()
