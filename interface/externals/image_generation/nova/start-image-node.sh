#!/bin/bash
# Entry point for launchd and for a run by hand. Binds 0.0.0.0 as the image node on ghost does.
# IMAGE_NODE_HOST=tailnet binds the tailnet address only, the way nova's other services do
# (waits for Tailscale at boot; only a utun interface counts).
set -u
S="$HOME/Data/AI/image-node"
host="${IMAGE_NODE_HOST:-0.0.0.0}"
if [ "$host" = "tailnet" ]; then
  host=""
  for _ in $(seq 1 60); do
    host=$(/sbin/ifconfig | /usr/bin/awk '
      /^[a-z0-9]+:/ { iface = $1 }
      iface ~ /^utun/ && /inet 100\./ { split($2, o, "."); if (o[2] >= 64 && o[2] <= 127) { print $2; exit } }')
    [ -n "$host" ] && break
    sleep 5
  done
  if [ -z "$host" ]; then
    echo "no tailnet address after 300 s; launchd will start this script again" >&2
    exit 1
  fi
fi
export IMAGE_NODE_HOST="$host"
export IMAGE_NODE_PORT="${IMAGE_NODE_PORT:-8000}"
cd "$S" || exit 1
exec "$HOME/Data/AI/.imagegen.venv/bin/python" -u server.py
