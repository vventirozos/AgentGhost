#!/bin/bash
# launchd entry point. Binds the tailnet address only, and waits for it at boot: launchd can start this before
# Tailscale is up, and falling back to another interface would put speech on the LAN.
# Only a utun interface counts: a 100.64/10 address on en0 would be a carrier's NAT, not the tailnet.
set -u
S="$HOME/Data/AI/stt-service"
ip=""
for _ in $(seq 1 60); do
  ip=$(/sbin/ifconfig | /usr/bin/awk '
    /^[a-z0-9]+:/ { iface = $1 }
    iface ~ /^utun/ && /inet 100\./ { split($2, o, "."); if (o[2] >= 64 && o[2] <= 127) { print $2; exit } }')
  [ -n "$ip" ] && break
  sleep 5
done
if [ -z "$ip" ]; then
  echo "no tailnet address after 300 s; launchd will start this script again" >&2
  exit 1
fi
export PYTHONPATH="$S/lib"
export TRANSCRIBE_LIBRARY="$S/native/transcribe-native-macos-arm64-metal/libtranscribe.dylib"
cd "$S/app" || exit 1
# The 2B model where its file is installed (nova), Nano everywhere else. Back to Nano: move the 2B file out of model/.
model="$S/model/cohere-transcribe-2.0-Q8_0.gguf"
[ -f "$model" ] || model="$S/model/cohere-transcribe-2.0-nano-Q8_0.gguf"
exec /opt/homebrew/bin/python3 -u stt_service.py --host "$ip" --port 8090 --model "$model" \
  --turn-model "$S/model/smart-turn-v3.2-Q8_0.gguf"
