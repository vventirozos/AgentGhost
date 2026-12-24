#!/bin/bash
# By-hand control for tests: ./ctl.sh start [ENV=VAL ...] | stop | status.  Uses GHOST_API_KEY from .test_key if present.
S="$HOME/Data/AI/image-node"; cd "$S" || exit 1
pids() { /usr/sbin/lsof -nP -t -iTCP:${IMAGE_NODE_PORT:-8000} -sTCP:LISTEN 2>/dev/null; }
case "${1:-status}" in
  start)
    shift
    [ -n "$(pids)" ] && { echo "already listening (pid $(pids))"; exit 1; }
    [ -f .test_key ] && export GHOST_API_KEY="$(cat .test_key)"
    # no launchd here to start the process again, so the idle restart is off unless asked for
    export IMAGE_NODE_IDLE_RESTART_GIB=0
    for kv in "$@"; do export "$kv"; done
    nohup ./start-image-node.sh >> test-run.log 2>&1 &
    for _ in $(seq 1 60); do sleep 2; curl -s -m 2 http://127.0.0.1:${IMAGE_NODE_PORT:-8000}/ready | grep -q true && { echo "ready (pid $(pids))"; exit 0; }; done
    echo "not ready after 120 s"; exit 1 ;;
  stop)
    p="$(pids)"; [ -z "$p" ] && { echo "not running"; exit 0; }
    kill -TERM $p; for _ in $(seq 1 40); do sleep 1; kill -0 $p 2>/dev/null || { echo "stopped"; exit 0; }; done
    kill -KILL $p; echo "killed after 40 s" ;;
  status)
    p="$(pids)"; [ -z "$p" ] && echo "not running" || { echo "pid $p"; curl -s -m 3 http://127.0.0.1:${IMAGE_NODE_PORT:-8000}/health; echo; } ;;
esac
