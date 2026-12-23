#!/bin/bash
# bundle.sh — the listening rules as one plain script on standard output: the dashboard's bargein.js, converse.js and
# shared.js (what of a reply is read aloud) with their `import` lines and `export` words taken out, then the app's own voice.js. The app runs it in
# JavaScriptCore, the tests under node: one set of rules for the page and the app.
set -euo pipefail
cd "$(dirname "$0")"
S=../../static
sed -E '/^import /d; s/^export (default )?//' "$S/bargein.js" "$S/dash/converse.js" "$S/dash/shared.js"
cat Resources/voice.js
