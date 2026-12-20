#!/usr/bin/env bash
# update-youtube-stack.sh — the remedy the YouTube route canary names (§4KH).
#
# When YouTube rotates its BotGuard challenge, yt-dlp and the PO-token helper
# (bgutil-ytdlp-pot-provider: the pip plugin AND the node server) must move
# together. This script does the steps IN A SAFE ORDER and PROVES the result
# with one live resolve over Tor. It is run BY THE OPERATOR on purpose: it
# upgrades third-party code and restarts a daemon — and it fetches from PyPI,
# GitHub and npm over the CLEAR from this host (operator egress, not the
# agent's; the agent's own traffic stays Tor-only).
#
# §4XZ (2026-12-18): yt-dlp, its solver scripts and the plugin live in THEIR
# OWN venv (YT_VENV, Python 3.11+), not the agent's. yt-dlp releases after
# 2026.10.21 need 3.11+, the agent's venv was 3.10 then (3.13 since §4YM), and `pip -U` there stopped
# at the October release without saying so: on the day YouTube changed its
# player this script "upgraded" to what was already installed. The agent
# (memory/youtube_ingest.py: ytdlp_python) runs yt-dlp from YT_VENV as soon as
# yt-dlp is installed in it, and from its own interpreter when it is not — so
# the first run of this script IS the migration, and its rollback moves the
# new venv aside. Step 3 also says so when pip's newest is behind PyPI's.
#
# §4PI (2026-10-15, ops review): the old order was pip FIRST, then clone/build
# (a build failure left the plugin new and the helper old), `rsync --delete`
# over the RUNNING daemon's build, a restart BEFORE the verify, and no
# rollback. Now: build into a scratch dir → stage the helper beside the live
# one → pip → atomic swap (the previous helper is kept as <POT_DIR>.prev) →
# restart → wait for /ping → verify; a failed build or pip changes nothing
# live, and a failed verify prints the rollback.
#
#   ./bin/update-youtube-stack.sh            # upgrade + verify
#   ./bin/update-youtube-stack.sh --verify   # only the live check
#   ./bin/update-youtube-stack.sh --rollback # put the previous helper + venv pins back
#
# Env: GHOST_YT_VENV (the yt-dlp venv, default ~/Data/AI/.ytdlp.venv),
# YT_PYTHON_BIN (the Python 3.11+ that venv is built from; default: the first
# of python3.14 … python3.11 found), GHOST_VENV (the agent's venv, default
# ~/Data/AI/.agent.venv — only the fallback interpreter for --verify),
# GHOST_YT_PLAYER_CLIENTS (default default,web_embedded), POT_DIR (default
# ~/Data/AI/PotProvider), POT_URL (default http://127.0.0.1:4416),
# TOR_PROXY (default socks5h://127.0.0.1:9050).
set -euo pipefail

AGENT_VENV="${GHOST_VENV:-$HOME/Data/AI/.agent.venv}"
VENV="${GHOST_YT_VENV:-$HOME/Data/AI/.ytdlp.venv}"
# the same default the agent uses (memory/youtube_ingest.py: PLAYER_CLIENTS);
# set-but-empty means yt-dlp's own choice, as it does there
YT_CLIENTS="${GHOST_YT_PLAYER_CLIENTS-default,web_embedded}"
FIRST_INSTALL_MARK="# first install of the yt-dlp venv: before it, yt-dlp ran from the agent's interpreter"
POT_DIR="${POT_DIR:-$HOME/Data/AI/PotProvider}"
POT_URL="${POT_URL:-http://127.0.0.1:4416}"
TOR_PROXY="${TOR_PROXY:-socks5h://127.0.0.1:9050}"
UPSTREAM="https://github.com/Brainicism/bgutil-ytdlp-pot-provider.git"
CANARY="https://www.youtube.com/watch?v=jNQXAC9IVRw"
PY="$VENV/bin/python"
LABEL="system/com.local.ghost-pot"

say() { printf '\n== %s\n' "$*"; }

# The interpreter the AGENT runs yt-dlp under — the rule of ytdlp_python():
# the yt-dlp venv once yt-dlp is installed in it, else the agent's own.
run_python() {
  local explicit="${GHOST_YT_PYTHON:-}"
  if [ -n "${explicit// /}" ]; then echo "$explicit"
  elif [ -x "$VENV/bin/python" ] && [ -f "$VENV/bin/yt-dlp" ]; then echo "$VENV/bin/python"
  else echo "$AGENT_VENV/bin/python"; fi
}

py_ok() { "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; }

pick_python() {   # a Python 3.11+ to build the yt-dlp venv from
  local n c
  if [ -n "${YT_PYTHON_BIN:-}" ]; then
    py_ok "$YT_PYTHON_BIN" && { echo "$YT_PYTHON_BIN"; return 0; }
    echo "YT_PYTHON_BIN=$YT_PYTHON_BIN is not a working Python 3.11+" >&2; return 1
  fi
  for n in python3.14 python3.13 python3.12 python3.11 python3.15 python3; do
    for c in "$(command -v "$n" 2>/dev/null || true)" "/opt/homebrew/bin/$n" "/usr/local/bin/$n"; do
      if [ -n "$c" ] && [ -x "$c" ] && py_ok "$c"; then echo "$c"; return 0; fi
    done
  done
  return 1
}

wait_ping() {   # the helper takes a few seconds to bind after a restart (§4PI R3-m6)
  local i
  for i in $(seq 1 30); do
    if curl -fsS -m 2 "$POT_URL/ping" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  return 1
}

verify() {
  say "helper /ping"
  if ! wait_ping; then echo "   the helper at $POT_URL does not answer /ping (waited 30 s)" >&2; return 1; fi
  curl -fsS -m 5 "$POT_URL/ping" && echo
  say "live resolve over Tor (up to 6 fresh circuits; ~4 in 10 pass with a good token)"
  # Per-attempt SOCKS username = a fresh Tor circuit (IsolateSOCKSAuth); the
  # scheme is forced to socks5h so DNS stays inside Tor. The error log is a
  # private temp file, not a shared /tmp name.
  local base scheme hostport i tag errlog py out
  local -a clients=()
  py="$(run_python)"
  [ -n "$YT_CLIENTS" ] && clients=(--extractor-args "youtube:player_client=$YT_CLIENTS")
  echo "   yt-dlp runs under $py ($("$py" -c 'import sys, yt_dlp; print("Python %d.%d, yt-dlp %s" % (sys.version_info[0], sys.version_info[1], yt_dlp.version.__version__))' 2>/dev/null || echo "yt-dlp NOT importable there"))"
  if [ -n "$YT_CLIENTS" ]; then echo "   player clients: $YT_CLIENTS"; else echo "   player clients: the choice of yt-dlp"; fi
  errlog="$(mktemp -t upd_yt_err)"
  base="${TOR_PROXY/socks5:\/\//socks5h://}"
  scheme="${base%%//*}//"; hostport="${base##*@}"; hostport="${hostport##*//}"
  for i in 1 2 3 4 5 6; do
    tag="upd${i}$RANDOM"
    if out="$("$py" -I -m yt_dlp --ignore-config --no-playlist --socket-timeout 30 \
         --proxy "${scheme}${tag}:x@${hostport}" \
         --js-runtimes "deno:$(command -v deno || echo /opt/homebrew/bin/deno)" \
         --extractor-args "youtubepot-bgutilhttp:base_url=$POT_URL" \
         ${clients[@]+"${clients[@]}"} \
         --skip-download --print "%(title)s|%(duration)s|audio=%(acodec)s" "$CANARY" 2>"$errlog")" && [ -n "$out" ]; then
      echo "   circuit $i: OK  $out"
      say "VERIFIED: the route resolves with the current yt-dlp + helper"
      case "$out" in
        *"|audio=none"|*"|audio=NA")
          echo "   NOTE: this circuit's session lists NO stream with audio. Captioned videos transcribe; a video"
          echo "   without captions needs a circuit whose session does (the agent rotates). That is YouTube's side." ;;
      esac
      rm -f "$errlog"
      return 0
    fi
    printf '   circuit %s: %s\n' "$i" "$(grep -m1 '^ERROR' "$errlog" | cut -c1-110)"
  done
  echo "NOT VERIFIED: every circuit refused. With a healthy stack this happens by chance about 5% of the time" >&2
  echo "(≈0.6^6) — run '$0 --verify' once more before concluding. If the errors say 'not a bot', YouTube's" >&2
  echo "challenge is ahead of the helper — check the upstream repo for a newer release; otherwise inspect $errlog." >&2
  return 1
}

rollback() {
  say "rollback"
  if [ ! -d "$POT_DIR.prev" ]; then
    echo "   no previous helper build at $POT_DIR.prev — nothing to roll back to (the venv is left as it is," >&2
    echo "   so the helper and the plugin stay a matched pair)." >&2
    return 1
  fi
  local rc=0
  sudo -n launchctl kill SIGTERM "$LABEL" 2>/dev/null || true
  rm -rf "$POT_DIR.rolledback"
  if [ -d "$POT_DIR" ]; then mv "$POT_DIR" "$POT_DIR.rolledback"; fi
  mv "$POT_DIR.prev" "$POT_DIR"
  echo "   helper: previous build restored (the rejected one is at $POT_DIR.rolledback)"
  # the pins saved beside the previous build (now POT_DIR again) are the ones that matched it
  if [ -f "$POT_DIR/PINS.prev" ] && grep -qF "$FIRST_INSTALL_MARK" "$POT_DIR/PINS.prev"; then
    # §4XZ: the update being undone CREATED the yt-dlp venv — move it aside and
    # the agent runs yt-dlp from its own interpreter again, as it did before
    rm -rf "$VENV.rolledback"
    if [ -d "$VENV" ]; then mv "$VENV" "$VENV.rolledback"; fi
    echo "   venv: the yt-dlp venv is moved to $VENV.rolledback — the agent is back on its own interpreter's yt-dlp"
    echo "   (plugin there: $("$AGENT_VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("bgutil-ytdlp-pot-provider"))' 2>/dev/null || echo "not installed") — it must match the helper version /ping prints below)"
  elif [ -f "$POT_DIR/PINS.prev" ] && grep -q '==' "$POT_DIR/PINS.prev"; then
    # review: a restore that did not happen is NOT a rollback — the helper is
    # the previous build now, and the plugin must be said to be whatever it is
    if [ ! -x "$PY" ]; then
      echo "   venv: NOT restored — there is no yt-dlp venv at $VENV to install the previous pins into:" >&2
      sed 's/^/      /' "$POT_DIR/PINS.prev" >&2
      rc=1
    elif "$PY" -m pip install -q --force-reinstall --no-deps -r "$POT_DIR/PINS.prev"; then
      echo "   venv: previous pins restored in $VENV: $(tr '\n' ' ' < "$POT_DIR/PINS.prev")"
    else
      echo "   venv: NOT restored — pip failed; the helper is the previous build but the plugin is not. Run again:" >&2
      echo "      $PY -m pip install --force-reinstall --no-deps -r $POT_DIR/PINS.prev" >&2
      rc=1
    fi
  else
    echo "   no PINS.prev beside the previous build — reinstall the matching plugin by hand: pip install bgutil-ytdlp-pot-provider==<its version>" >&2
    rc=1
  fi
  sudo -n launchctl kickstart -k "$LABEL"
  if wait_ping; then echo "   helper up: $(curl -fsS -m 5 "$POT_URL/ping" 2>/dev/null || true)"
  else echo "   helper not answering after the rollback — check: sudo launchctl print $LABEL" >&2; rc=1; fi
  return $rc
}

plan() {   # the order of operations, for the operator and for the pin that guards it
  cat <<'PLAN'
1 resolve the newest plugin release (nothing installed; an empty yt-dlp venv is made if there is none — the agent ignores it until yt-dlp is in it)
2 clone + build the helper in a private scratch dir, stage it beside the live one
3 pip upgrade yt-dlp + its solver scripts + the plugin in the yt-dlp venv, never the agent's (previous pins saved beside the previous helper for --rollback); say so when pip's newest is behind PyPI's
4 swap the helper atomically (previous build kept as <POT_DIR>.prev), restart, wait for /ping
5 verify over 6 fresh circuits; on failure: re-run --verify once, then --rollback
PLAN
}

case "${1:-}" in
  --verify) verify; exit $? ;;
  --rollback) rollback; exit $? ;;
  --plan) plan; exit 0 ;;
  --which-python) run_python; exit 0 ;;
esac

say "0/5 preflight"
sudo -n true 2>/dev/null || { echo "passwordless sudo is required (the daemon restart in step 4); nothing was changed." >&2; exit 2; }
command -v node >/dev/null && command -v npm >/dev/null && command -v git >/dev/null || { echo "node, npm and git are required; nothing was changed." >&2; exit 2; }
# review: GHOST_YT_VENV pointed at the agent's own venv would have that venv
# (Python 3.10, under a running agent) moved aside by the next block
if [ "${VENV%/}" = "${AGENT_VENV%/}" ] || [ "$VENV" -ef "$AGENT_VENV" ]; then
  echo "GHOST_YT_VENV is the agent's own venv ($AGENT_VENV) — the yt-dlp venv must be a separate one; nothing was changed." >&2; exit 2
fi
if [ ! -e "$VENV" ] || ! py_ok "$PY"; then
  # found BEFORE anything is moved, so "nothing was changed" is true when there is none
  BASE_PY="$(pick_python)" || { echo "a Python 3.11+ is required for the yt-dlp venv (brew install python@3.14, or set YT_PYTHON_BIN); nothing was changed." >&2; exit 2; }
fi
if [ -e "$VENV" ] && ! py_ok "$PY"; then
  # its base interpreter is gone (a removed Homebrew Python) or it is older than 3.11
  echo "   the yt-dlp venv at $VENV has no working Python 3.11+ — kept as $VENV.broken, building a new one"
  rm -rf "$VENV.broken"; mv "$VENV" "$VENV.broken"
fi
if [ ! -e "$VENV" ]; then
  "$BASE_PY" -m venv "$VENV"
  echo "   made the yt-dlp venv at $VENV from $BASE_PY ($("$PY" -c 'import platform; print(platform.python_version())')) — empty, so the agent does not use it yet"
fi
BUILD_DIR="$(mktemp -d -t bgutil-pot-build)"
# review: the agent runs yt-dlp from the venv from the moment yt-dlp is in it
# (step 3), which is BEFORE the helper is swapped (step 4). A run that dies in
# between must not leave that half-state silently — nor leave a first install
# behind for the next run to mistake for "the previous version".
FIRST_INSTALL=0; PIP_STARTED=0; SWAPPED=0
on_exit() {
  local code=$?
  rm -rf "$BUILD_DIR"
  if [ "$PIP_STARTED" = 1 ] && [ "$SWAPPED" = 0 ]; then
    echo >&2
    if [ "$FIRST_INSTALL" = 1 ]; then
      rm -rf "$VENV.failed"
      if [ -d "$VENV" ]; then mv "$VENV" "$VENV.failed"; fi
      echo "STOPPED before the helper was swapped. The new yt-dlp venv is moved to $VENV.failed, so the agent" >&2
      echo "still runs yt-dlp from its own interpreter with the helper it had: nothing live was changed. Re-run when fixed." >&2
    else
      echo "STOPPED before the helper was swapped: the yt-dlp venv may already hold the NEW yt-dlp + plugin while the" >&2
      echo "helper is still the old build. Re-run this script, or put the previous versions back:" >&2
      echo "   $PY -m pip install --force-reinstall --no-deps -r $POT_DIR/PINS.prev" >&2
    fi
  fi
  exit $code
}
trap on_exit EXIT

say "1/5 resolving the newest plugin release (nothing installed yet)"
PLUGIN_VER="$( { "$PY" -m pip index versions bgutil-ytdlp-pot-provider 2>/dev/null || true; } | sed -n 's/^bgutil-ytdlp-pot-provider (\([^)]*\)).*/\1/p' | head -1)"
[ -n "$PLUGIN_VER" ] || { echo "   could not read the newest plugin version from PyPI; nothing was changed." >&2; exit 3; }
echo "   newest plugin: $PLUGIN_VER (installed: $("$PY" -c 'import importlib.metadata as m; print(m.version("bgutil-ytdlp-pot-provider"))' 2>/dev/null || echo none))"

say "2/5 building the helper server at the release matching the plugin ($PLUGIN_VER) — in $BUILD_DIR"
git clone -q "$UPSTREAM" "$BUILD_DIR"
( cd "$BUILD_DIR" && { git checkout -q "$PLUGIN_VER" 2>/dev/null || git checkout -q "v$PLUGIN_VER" 2>/dev/null \
    || echo "   (no tag $PLUGIN_VER / v$PLUGIN_VER upstream — building the default branch; the plugin and server protocol are versioned together, so verify below is the arbiter)"; } )
( cd "$BUILD_DIR/server" && npm install --no-audit --no-fund --loglevel=error && npx tsc )
STAGE="$POT_DIR.new"; rm -rf "$STAGE"; mkdir -p "$STAGE"
rsync -a "$BUILD_DIR/server/build" "$BUILD_DIR/server/node_modules" "$BUILD_DIR/server/package.json" "$STAGE/"
( cd "$BUILD_DIR" && git rev-parse --short HEAD ) > "$STAGE/UPSTREAM_COMMIT"
echo "   staged helper at commit $(cat "$STAGE/UPSTREAM_COMMIT") → $STAGE (the live helper is untouched)"

say "3/5 upgrading yt-dlp + the PO-token plugin in the yt-dlp venv $VENV (the agent's venv is not touched)"
# the previous pins live with the PREVIOUS helper (POT_DIR is still the old
# build here; it becomes <POT_DIR>.prev at the swap, which is what --rollback restores)
mkdir -p "$POT_DIR"
if [ -f "$VENV/bin/yt-dlp" ]; then
  # all three or none: a partial file would "restore" one package and call it a rollback
  if ! "$PY" -c 'import yt_dlp, importlib.metadata as m
print("yt-dlp==" + yt_dlp.version.__version__); print("bgutil-ytdlp-pot-provider==" + m.version("bgutil-ytdlp-pot-provider"))
try: print("yt-dlp-ejs==" + m.version("yt-dlp-ejs"))
except m.PackageNotFoundError: pass' > "$POT_DIR/PINS.prev.tmp" 2>/dev/null; then
    rm -f "$POT_DIR/PINS.prev.tmp"
    echo "   could not read the versions installed in $VENV (yt-dlp or the plugin does not import there); nothing was changed." >&2
    echo "   Move that venv aside and re-run: it will be built afresh." >&2
    exit 3
  fi
  mv "$POT_DIR/PINS.prev.tmp" "$POT_DIR/PINS.prev"
else
  FIRST_INSTALL=1
  echo "$FIRST_INSTALL_MARK" > "$POT_DIR/PINS.prev"
fi
# ONE pip transaction: yt-dlp, the JS-challenge solver scripts at the version
# this yt-dlp pins (§4RR — its `default` extra; without them every fetch warns
# "n challenge solving failed" and formats go missing) and the plugin. The
# extra also brings requests/urllib3/websockets, which is why it was avoided
# while this was the AGENT's venv; here nothing else depends on them.
PIP_STARTED=1
"$PY" -m pip install -q --disable-pip-version-check -U "yt-dlp[default]" "bgutil-ytdlp-pot-provider==$PLUGIN_VER"
"$PY" -c 'import yt_dlp, importlib.metadata as m
try: ejs = m.version("yt-dlp-ejs")
except m.PackageNotFoundError: ejs = "not installed"
print("   yt-dlp", yt_dlp.version.__version__, "| plugin", m.version("bgutil-ytdlp-pot-provider"), "| ejs", ejs)'
# §4XZ: `pip -U` installs the newest release THIS Python may run and says
# nothing about a newer one it may not. Say it.
"$PY" - <<'BEHIND' || true
import json, sys, urllib.request
import yt_dlp
have = yt_dlp.version.__version__
try:
    with urllib.request.urlopen("https://pypi.org/pypi/yt-dlp/json", timeout=20) as r:
        info = json.load(r)["info"]
except Exception as exc:
    print(f"   (could not ask PyPI for the newest yt-dlp: {type(exc).__name__})")
    raise SystemExit(0)
key = lambda v: tuple(int(x) for x in v.split(".") if x.isdigit())
if key(info["version"]) > key(have):
    print(f"   WARNING: PyPI's newest yt-dlp is {info['version']} (needs Python {info.get('requires_python') or '?'}); "
          f"this venv runs Python {sys.version_info[0]}.{sys.version_info[1]} and pip stopped at {have}.")
    print("   Rebuild the yt-dlp venv on a newer Python: move it aside and re-run with YT_PYTHON_BIN=<python>.")
else:
    print(f"   yt-dlp {have} is PyPI's newest")
BEHIND

say "4/5 swapping the helper and restarting $LABEL"
sudo -n launchctl kill SIGTERM "$LABEL" 2>/dev/null || true
rm -rf "$POT_DIR.prev"
if [ -d "$POT_DIR" ]; then mv "$POT_DIR" "$POT_DIR.prev"; fi
mv "$STAGE" "$POT_DIR"
SWAPPED=1
sudo -n launchctl kickstart -k "$LABEL"

say "5/5 verifying"
if verify; then
  echo
  echo "Done. Ask the agent's canary to confirm now (it will post RECOVERED if it had reported a failure):"
  echo "  curl -s -X POST -H \"X-Ghost-Key: \$(cat ~/Data/AI/.ghost_api_key)\" http://127.0.0.1:8000/api/youtube-canary/run"
  echo "  then: curl -s -H \"X-Ghost-Key: ...\" http://127.0.0.1:8000/api/health | jq .youtube_route"
  echo "The previous helper build stays at $POT_DIR.prev until the next update."
else
  echo
  echo "The new stack did not verify. Re-run '$0 --verify' once (a 0/6 is ~5% luck on a healthy stack);" >&2
  echo "if it fails again: '$0 --rollback' restores the previous helper and the previous venv pins." >&2
  exit 1
fi
