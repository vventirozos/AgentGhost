#!/bin/bash
# install.sh USER@LAPTOP AGENT_ADDRESS [KEY_FILE] [DASHBOARD_ADDRESS] — put the built app on a Mac and start it there.
#   ./build.sh && ./install.sh mylaptop http://my-agent.example:8000 ~/Data/AI/.ghost_api_key https://my-agent.example:8080
# The dashboard's address is where voice goes too; without one the app tries the agent's host on port 8080, over https.
# An older "Ghost Screen" on that Mac is replaced: its settings and its screen permission carry over.
# The key travels over ssh into a file only that user can read; the app moves it to the Keychain at its first start.
# Give the key with every update too: each build has to save its own copy.
set -euo pipefail
cd "$(dirname "$0")"
[ $# -ge 2 ] || { sed -n '2,5p' "$0" | cut -c3-; exit 2; }
HOST="$1"; ADDR="$2"; KEYFILE="${3:-}"; DASH="${4:-}"; APP="build/Ghost AI.app"
if [ -n "$KEYFILE" ] && ! grep -q '[^[:space:]]' "$KEYFILE"; then echo "no key in $KEYFILE" >&2; exit 1; fi
codesign --verify --strict "$APP"
ditto -c -k --keepParent "$APP" build/app.zip
ssh "$HOST" 'rm -rf /tmp/ghost-screen && mkdir -m 700 /tmp/ghost-screen && cat > /tmp/ghost-screen/app.zip &&
  cd /tmp/ghost-screen && ditto -x -k app.zip . && codesign --verify --strict "Ghost AI.app"' < build/app.zip
# the old one has to be gone first: opening the app would only bring the running one to the front, with the key left in its file
ssh "$HOST" 'for P in "$HOME/Applications/Ghost AI.app/Contents/MacOS/Ghost AI" "$HOME/Applications/Ghost Screen.app/Contents/MacOS/Ghost Screen"; do
    pkill -f "^$P" || true
    for i in 1 2 3 4 5 6 7 8 9 10 11; do pgrep -f "^$P" >/dev/null || break; [ $i -lt 11 ] || { echo "the running app does not stop: quit it there and try again" >&2; exit 1; }; sleep 0.5; done
  done' </dev/null
/usr/bin/python3 -I -c 'import json,sys
o = {"address": sys.argv[1]}
if sys.argv[2]: o["key"] = open(sys.argv[2]).read().strip()
if sys.argv[3]: o["dashboard"] = sys.argv[3]
print(json.dumps(o))' "$ADDR" "$KEYFILE" "$DASH" |
  ssh "$HOST" 'umask 077; d="$HOME/Library/Application Support/Ghost AI"; mkdir -p "$d"; cat > "$d/setup.json"'
# macOS lets only the build that saved the key read it without asking for the login password: the old entry goes, and
# the new build saves its own from the file above. Without a key here the entry stays, and macOS asks.
if [ -n "$KEYFILE" ]; then
  ssh "$HOST" 'security delete-generic-password -s "Ghost Screen" -a "agent key" >/dev/null 2>&1; r=$?
    [ $r -eq 0 ] || [ $r -eq 44 ] || echo "the old key could not be removed ($r): macOS may ask for the login password once" >&2' </dev/null
else echo "no key given: after an update macOS may ask for the login password before the app can read the saved one" >&2; fi
ssh "$HOST" 'set -e; cd /tmp/ghost-screen
  mkdir -p "$HOME/Applications"; rm -rf "$HOME/Applications/Ghost Screen.app" "$HOME/Applications/Ghost AI.app"; ditto "Ghost AI.app" "$HOME/Applications/Ghost AI.app"
  rm -rf /tmp/ghost-screen; open "$HOME/Applications/Ghost AI.app"; echo "installed in ~/Applications and started"' </dev/null
