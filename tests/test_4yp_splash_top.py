"""§4YP: scripts/splash-top — the Splash twin of llama-top (log lines + /status).

Its own --self-test covers the parser (Splash's request lines, llama lines ignored,
a replayed line keeping its time), the /status fold (prefill/decode/released/
loading and rates from deltas) and the themes; this runs it headless."""
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "splash-top"


def test_splash_top_self_test_passes():
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), "--self-test"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL PASS" in r.stdout


def test_splash_top_refuses_a_non_terminal():
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), "--server", ""],
                       capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "interactive terminal" in r.stderr
