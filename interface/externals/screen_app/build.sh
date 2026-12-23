#!/bin/bash
# build.sh — compile, test and sign "Ghost AI.app" into build/. Needs only Apple's Command Line Tools.
# The signature is made with a certificate of your own, created once in its own keychain: macOS ties the screen
# permission to the signer, so an update signed the same way keeps it. Keep that keychain (GHOST_SCREEN_SIGN_DIR).
set -euo pipefail
cd "$(dirname "$0")"
SIGN_DIR="${GHOST_SCREEN_SIGN_DIR:-$HOME/.ghost-screen-signing}"; CERT="Ghost Screen Signing"
KC="$SIGN_DIR/signing.keychain-db"; PW="$SIGN_DIR/password"
APP="build/Ghost AI.app"
rm -rf build; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
swiftc -O -target arm64-apple-macos15.0 Sources/*.swift -o "$APP/Contents/MacOS/Ghost AI"
cp Info.plist "$APP/Contents/Info.plist"
./bundle.sh > "$APP/Contents/Resources/voice-rules.js"       # the dashboard's listening rules and the app's own, one script
GHOST_AI_RULES="$APP/Contents/Resources/voice-rules.js" "$APP/Contents/MacOS/Ghost AI" --self-test | tail -1
mkdir -p build/Ghost.iconset                                 # the icon is drawn by the app's own code (Look.swift)
"$APP/Contents/MacOS/Ghost AI" --icons build/Ghost.iconset
iconutil -c icns build/Ghost.iconset -o "$APP/Contents/Resources/Ghost.icns"

# (secrets go through files and standard input: an argument is readable in `ps`)
sec() { printf '%s\n' "$1" | security -i >/dev/null; }
if [ ! -f "$SIGN_DIR/ready" ]; then                 # written last: a first run that stopped half-way starts again
  mkdir -p "$SIGN_DIR"; chmod 700 "$SIGN_DIR"; T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
  if [ -f "$KC" ]; then security delete-keychain "$KC" || rm -f "$KC"; fi
  (umask 077; /usr/bin/openssl rand -hex 24 > "$PW")
  /usr/bin/openssl req -x509 -newkey rsa:2048 -sha256 -days 7300 -nodes -subj "/CN=$CERT" -keyout "$T/k.pem" -out "$T/c.pem" \
    -addext "keyUsage=critical,digitalSignature" -addext "extendedKeyUsage=critical,codeSigning" 2>/dev/null
  /usr/bin/openssl pkcs12 -export -inkey "$T/k.pem" -in "$T/c.pem" -out "$T/c.p12" -passout "file:$PW" -name "$CERT"
  P="$(cat "$PW")"
  sec "create-keychain -p $P \"$KC\""
  sec "set-keychain-settings \"$KC\""
  sec "import \"$T/c.p12\" -k \"$KC\" -P $P -T /usr/bin/codesign"
  sec "unlock-keychain -p $P \"$KC\""
  sec "set-key-partition-list -S apple-tool:,apple: -s -k $P \"$KC\""
  security find-certificate -c "$CERT" "$KC" >/dev/null && touch "$SIGN_DIR/ready"
fi
sec "unlock-keychain -p $(cat "$PW") \"$KC\""
# codesign looks only in the search list: ours is added for the signing and taken out again
OLD=(); while IFS= read -r l; do OLD+=("$(echo "$l" | sed -E 's/^ *"(.*)"$/\1/')"); done < <(security list-keychains -d user)
restore() { security list-keychains -d user -s ${OLD[@]+"${OLD[@]}"}; }
trap 'restore; if [ -n "${T:-}" ]; then rm -rf "$T"; fi' EXIT
security list-keychains -d user -s ${OLD[@]+"${OLD[@]}"} "$KC"
SHA="$(security find-certificate -c "$CERT" -Z "$KC" | sed -n 's/^SHA-1 hash: //p' | head -1)"
codesign --force --options runtime --entitlements Entitlements.plist --sign "$SHA" --keychain "$KC" "$APP"
codesign -d --entitlements - "$APP" 2>/dev/null | grep -q audio-input || { echo "the microphone entitlement is missing from the signature" >&2; exit 1; }
codesign --verify --strict "$APP"
codesign -d -r- "$APP" 2>&1 | grep designated
echo "built: $PWD/$APP"
