#!/usr/bin/env python3
"""Headers for a script that talks to a running agent.

A script's turn is test traffic: it carries `X-Ghost-Origin: probe`, so the agent does not record it as the
owner's or learn from it, and the agent's key. Every script that posts to a chat route takes its headers from
`probe_headers` (tests/test_5ao_scripts_probe_mark.py walks scripts/ for that).

    from live_agent import probe_headers
    httpx.post(url + "/api/chat", json=body, headers=probe_headers())

The key: `$GHOST_KEY_FILE`, else `$GHOST_API_KEY`, else `.ghost_api_key` beside the repository, else
`~/Data/AI/.ghost_api_key` (the order scripts/model_scorecard.py tries them in).

Shell scripts read the same headers as a curl header file, so the key is not on a command line:

    curl -H @<(python3 scripts/live_agent.py headers) ...
    curl -H @<(python3 scripts/live_agent.py headers --owner) ...   # a real owner turn: the key, no mark
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ORIGIN_HEADER = "X-Ghost-Origin"
KEY_HEADER = "X-Ghost-Key"


def agent_keys():
    """The agent's key, every place it may be, in the order tried."""
    out = []
    for f in (os.environ.get("GHOST_KEY_FILE", "").strip(), None,
              str(REPO.parent / ".ghost_api_key"), "~/Data/AI/.ghost_api_key"):
        if f is None:
            k = os.environ.get("GHOST_API_KEY", "").strip()
        else:
            try:
                k = Path(f).expanduser().read_text(encoding="utf-8").strip() if f else ""
            except OSError:
                k = ""
        if k and k not in out:
            out.append(k)
    return out


def agent_key(explicit=""):
    """`explicit` when given (a --api-key argument), else the first key found, else ""."""
    explicit = str(explicit or "").strip()
    if explicit:
        return explicit
    keys = agent_keys()
    return keys[0] if keys else ""


def owner_headers(key="", extra=None, keyed=True):
    """The key alone: a turn the agent takes as the owner's. Only for a script whose purpose is an owner turn."""
    out = dict(extra or {})
    k = agent_key(key) if keyed else ""
    if k:
        out[KEY_HEADER] = k
    return out


def probe_headers(key="", extra=None, keyed=True):
    """The probe mark and the key (`key`, or the one found), over `extra`. `keyed=False` sends no key."""
    out = owner_headers(key, extra, keyed)
    out[ORIGIN_HEADER] = "probe"
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["headers"] and set(argv[1:]) <= {"--owner"}:
        h = owner_headers() if "--owner" in argv else probe_headers()
        sys.stdout.write("".join(f"{k}: {v}\n" for k, v in h.items()))
        return 0
    sys.stderr.write("usage: live_agent.py headers [--owner]\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
