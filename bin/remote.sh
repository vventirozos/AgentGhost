#!/bin/bash
# remote.sh — reach a local port of this host from elsewhere, through Tailscale:
# tailnet-only (serve) or the public internet (funnel). Operator tool, run ON THE
# HOST. Run with --help for usage.
#
# 2026-12-18: one script in place of serve-remote.sh, unserve-remote.sh,
# funnel-remote.sh and unfunnel-remote.sh (removed):
#   serve-remote.sh A [B]   -> remote.sh serve A [B]
#   unserve-remote.sh [X]   -> remote.sh off [X]            (default: all)
#   funnel-remote.sh A [B]  -> remote.sh funnel A [B]
#   unfunnel-remote.sh [X]  -> remote.sh off --public [X]   (default: all)
# The agent prints the full path of THIS file with `serve <port>` to its owner
# (GHOST_REMOTE_SCRIPT names another script). Lives in the agent repository
# (bin/remote.sh); an ops folder on PATH may hold a link to it. Behaviour is pinned by tests/test_remote_serve_scripts.py.

set -euo pipefail
ME="$(basename "$0")"
FUNNEL_PORTS="443 8443 10000"

help() {
    cat <<EOF
remote.sh — reach a local port of this host from elsewhere, through Tailscale.

Usage:
  remote.sh serve  [-n] [-f] <local_port> [port]   tailnet only (your own devices)
  remote.sh funnel [-n] [-f] <local_port> [port]   PUBLIC INTERNET
  remote.sh off    [-n] [--public] [<port> | all]  remove a mapping
  remote.sh status                                 what is mapped now
  remote.sh --help

  serve    HTTPS on your tailnet, real certificate, nothing public.
           The port defaults to the local port.
  funnel   Anyone on the internet can reach it: the service must do its own
           authentication. The port is 443 (default), 8443 or 10000.
           (serve and funnel: a local service that speaks HTTPS itself is
           detected and reached over HTTPS.)
  off      Removes the mapping on that port, public or not. "all" (the
           default) removes every mapping. With --public only public
           mappings are removed; tailnet-only ones stay.

Options:
  -n, --dry-run   show what would be done and change nothing
  -f, --force     serve/funnel: replace a different mapping on that port
      --public    off: only public mappings
  -h, --help      show this help

Examples:
  serve
    remote.sh serve 8100            tailnet: https://<host>:8100/ -> local 8100
    remote.sh serve 8100 9000       tailnet: https://<host>:9000/ -> local 8100
    remote.sh serve -n 8100         only say what would happen
    remote.sh serve -f 8101 8100    port 8100 now points at local 8101

  funnel
    remote.sh funnel 8100           public: https://<host>/ (port 443) -> local 8100
    remote.sh funnel 8100 8443      public: https://<host>:8443/ -> local 8100
    remote.sh funnel 8080           public: the web interface (HTTPS, needs its key)
    remote.sh funnel -f 8100        make public a port 443 that is mapped already

  off
    remote.sh off 8100              remove the mapping on port 8100
    remote.sh off -n                list every mapping that "off" would remove
    remote.sh off                   remove every mapping (same as: off all)
    remote.sh off --public 443      take 443 off the internet, if it is public
    remote.sh off --public          take everything off the internet,
                                    keep the tailnet-only mappings

  status
    remote.sh status                one line per mapping: kind, port, URL, target

Environment:
  GHOST_TAILSCALE_BIN   path of the tailscale CLI, if it is not found

Exit status: 0 done or nothing to do, 1 failed, 2 wrong usage.
EOF
}
die()   { echo "$ME: $*" >&2; exit 1; }
wrong() { echo "$ME: $*" >&2; echo "Try '$ME --help'." >&2; exit 2; }

# ── the command ─────────────────────────────────────────────────────────────
PUBLIC_ONLY=0
[ $# -ge 1 ] || wrong "missing command (serve, funnel, off, status)"
case "$1" in
    -h|--help|help) help; exit 0 ;;
    serve|funnel|off|status) CMD="$1"; shift ;;
    *) wrong "unknown command '$1' (serve, funnel, off, status)" ;;
esac

DRY=0; FORCE=0; ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) help; exit 0 ;;
        -n|--dry-run) DRY=1 ;;
        -f|--force) [ "$CMD" = serve ] || [ "$CMD" = funnel ] || wrong "--force is for serve and funnel"; FORCE=1 ;;
        --public) [ "$CMD" = off ] || wrong "--public is for off"; PUBLIC_ONLY=1 ;;
        --) shift; while [ $# -gt 0 ]; do ARGS+=("$1"); shift; done; break ;;
        -*) wrong "unknown option '$1'" ;;
        *) ARGS+=("$1") ;;
    esac
    shift
done
NARGS=${#ARGS[@]}

is_port() { case "$1" in ''|*[!0-9]*) return 1 ;; esac; [ "$1" -ge 1 ] && [ "$1" -le 65535 ]; }
need_port() { is_port "$1" || wrong "'$1' is not a port number (1-65535)"; }

# everything about the arguments is checked before tailscale is touched
case "$CMD" in
    serve|funnel)
        [ "$NARGS" -ge 1 ] || wrong "missing <local_port>"
        [ "$NARGS" -le 2 ] || wrong "too many arguments"
        LOCAL_PORT="${ARGS[0]}"; need_port "$LOCAL_PORT"
        if [ "$CMD" = serve ]; then
            PORT="${ARGS[1]:-$LOCAL_PORT}"; need_port "$PORT"      # 1:1 by default
        else
            PORT="${ARGS[1]:-443}"
            case " $FUNNEL_PORTS " in *" $PORT "*) ;; *) wrong "a public port must be 443, 8443 or 10000 (got '$PORT')" ;; esac
        fi ;;
    off)
        [ "$NARGS" -le 1 ] || wrong "too many arguments"
        TARGET="${ARGS[0]:-all}"
        [ "$TARGET" = all ] || need_port "$TARGET" ;;
    status)
        [ "$NARGS" -eq 0 ] || wrong "status takes no arguments" ;;
esac

# ── tailscale ───────────────────────────────────────────────────────────────
# On macOS with the GUI app the CLI is NOT on PATH: it lives in the app bundle.
find_tailscale() {
    if [ -n "${GHOST_TAILSCALE_BIN:-}" ] && [ -x "${GHOST_TAILSCALE_BIN}" ]; then
        echo "${GHOST_TAILSCALE_BIN}"; return 0
    fi
    if command -v tailscale >/dev/null 2>&1; then command -v tailscale; return 0; fi
    for c in /Applications/Tailscale.app/Contents/MacOS/Tailscale \
             /opt/homebrew/bin/tailscale /usr/local/bin/tailscale; do
        [ -x "$c" ] && { echo "$c"; return 0; }
    done
    return 1
}
TS="$(find_tailscale)" || die "tailscale CLI not found; set GHOST_TAILSCALE_BIN"
command -v jq >/dev/null 2>&1 || die "jq is needed to read the tailscale config"

# One line per mapped port: port <TAB> public|tailnet <TAB> target <TAB> host
mappings() {
    local c
    c="$("$TS" serve status --json 2>/dev/null)" || return 1
    [ -n "$c" ] || c='{}'
    jq -r '
        . as $c
        | [($c.Web // {}) | to_entries[]
            | { port: (.key | split(":") | last), host: (.key | split(":") | first),
                public: (($c.AllowFunnel // {})[.key] // false),
                target: ((.value.Handlers // {}) | to_entries
                         | map(.value.Proxy // .value.Path // .value.Text // "?") | join(",")) }] as $web
        | ($web | map(.port)) as $seen
        | $web + [($c.TCP // {}) | to_entries[] | select(.key as $k | $seen | index($k) | not)
                  | { port: .key, host: "", public: false, target: ("tcp " + (.value.TCPForward // "?")) }]
        | sort_by(.port | tonumber) | .[]
        | [.port, (if .public then "public" else "tailnet" end), .target, .host] | @tsv' <<<"$c"
}
field() { awk -F'\t' -v p="$2" -v n="$3" '$1 == p { print $n; exit }' <<<"$1"; }   # field <mappings> <port> <n>
url_of() { local h; h="$(field "$1" "$2" 4)"; [ -n "$h" ] || { echo "port $2"; return; }
           if [ "$2" = 443 ]; then echo "https://$h/"; else echo "https://$h:$2/"; fi; }

# tailscale's own chatter is shown only when it fails, or when it stops to ask for
# something (enabling HTTPS or Funnel for the tailnet prints a link and waits)
quiet() {
    local out pid shown=0 rc=0
    out="$(mktemp)"
    "$@" >"$out" 2>&1 &
    pid=$!
    for _ in $(seq 1 100); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    if kill -0 "$pid" 2>/dev/null; then cat "$out" >&2; shown=1; fi
    wait "$pid" || rc=$?
    if [ "$rc" -ne 0 ] && [ "$shown" -eq 0 ]; then cat "$out" >&2; fi
    rm -f "$out"
    return "$rc"
}

MAP="$(mappings)" || die "cannot read the tailscale config (is tailscale running?)"

# local_target <port>: the address tailscale must proxy to. A service that speaks HTTPS itself (the web
# interface on 8080) answers plain HTTP with nothing, so it needs https; "+insecure" because its certificate
# is for the host's name, not for 127.0.0.1 (this hop never leaves the host). A finished TLS handshake
# decides, not the HTTP answer. Nothing listening, or no curl: plain http, as before.
local_target() {
    local tls
    tls="$(curl -sk --noproxy '*' --max-time 3 -o /dev/null -w '%{time_appconnect}' "https://127.0.0.1:$1/" 2>/dev/null)" || true
    case "$tls" in
        *[1-9]*) echo "https+insecure://127.0.0.1:$1" ;;
        *) echo "http://127.0.0.1:$1" ;;
    esac
}

# remove_port <port>: whatever is on it
remove_port() {
    local kind target
    kind="$(field "$MAP" "$1" 2)"; target="$(field "$MAP" "$1" 3)"
    if [ "$kind" = public ]; then quiet "$TS" funnel --https="$1" off
    elif [ "${target#tcp }" != "$target" ]; then quiet "$TS" serve --tcp="$1" off
    else quiet "$TS" serve --https="$1" off; fi
}

case "$CMD" in
status)
    if [ -z "$MAP" ]; then echo "Nothing is mapped."; exit 0; fi
    while IFS=$'\t' read -r p kind target _; do
        printf '%-8s %-6s %s  ->  %s\n' "$kind" "$p" "$(url_of "$MAP" "$p")" "$target"
    done <<<"$MAP"
    ;;

serve|funnel)
    WANT="$(local_target "$LOCAL_PORT")"
    if [ "$CMD" = funnel ]; then KIND=public; LABEL="PUBLIC"; else KIND=tailnet; LABEL="Tailnet only"; fi
    NOW_KIND="$(field "$MAP" "$PORT" 2)"; NOW_TARGET="$(field "$MAP" "$PORT" 3)"
    if [ "$NOW_KIND" = "$KIND" ] && [ "$NOW_TARGET" = "$WANT" ]; then
        echo "Already there: $(url_of "$MAP" "$PORT") -> $WANT ($KIND). Nothing to do."
        exit 0
    fi
    if [ -n "$NOW_KIND" ] && [ "$FORCE" -ne 1 ]; then
        die "port $PORT is already mapped ($NOW_KIND, $NOW_TARGET). Use --force to replace it, or pick another port."
    fi
    if [ -x /usr/sbin/lsof ] && ! /usr/sbin/lsof -nP -iTCP:"$LOCAL_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
        echo "$ME: warning: nothing is listening on port $LOCAL_PORT on this host; the mapping is made anyway." >&2
        [ "$CMD" = funnel ] || echo "$ME:          (a sandbox service must use a PUBLISHED port, 8100-8104 by default, and bind 0.0.0.0)" >&2
    fi
    if [ "$DRY" -eq 1 ]; then
        echo "Would map port $PORT ($KIND) -> $WANT${NOW_KIND:+, replacing: $NOW_KIND $NOW_TARGET}. Nothing changed."
        exit 0
    fi
    # replacing a public mapping by a tailnet one: take it off the internet first
    if [ "$CMD" = serve ] && [ "$NOW_KIND" = public ]; then
        remove_port "$PORT" || die "could not take port $PORT off the public internet first"
    fi
    quiet "$TS" "$CMD" --bg --yes --https="$PORT" "$WANT" || die "tailscale could not make the mapping"
    MAP="$(mappings)" || die "cannot read the tailscale config back"
    if [ "$(field "$MAP" "$PORT" 2)" != "$KIND" ] || [ "$(field "$MAP" "$PORT" 3)" != "$WANT" ]; then
        die "tailscale reported success, but port $PORT is not mapped as asked; check: $ME status"
    fi
    echo "$LABEL: $(url_of "$MAP" "$PORT") -> $WANT"
    echo "Remove: remote.sh off $PORT"
    ;;

off)
    if [ "$TARGET" = all ]; then
        LIST="$(awk -F'\t' -v only="$PUBLIC_ONLY" '!only || $2 == "public" { print $1 }' <<<"$MAP")"
        if [ -z "$LIST" ]; then
            if [ "$PUBLIC_ONLY" -eq 1 ]; then echo "Nothing is public. Nothing to do."; else echo "Nothing is mapped. Nothing to do."; fi
            exit 0
        fi
    else
        KIND="$(field "$MAP" "$TARGET" 2)"
        if [ -z "$KIND" ]; then echo "Port $TARGET is not mapped. Nothing to do."; exit 0; fi
        if [ "$PUBLIC_ONLY" -eq 1 ] && [ "$KIND" != public ]; then
            echo "Port $TARGET is tailnet-only, not public. Left alone (remote.sh off $TARGET removes it)."
            exit 0
        fi
        LIST="$TARGET"
    fi
    rc=0
    for p in $LIST; do
        what="$(field "$MAP" "$p" 2) port $p -> $(field "$MAP" "$p" 3)"
        if [ "$DRY" -eq 1 ]; then echo "Would remove: $what. Nothing changed."; continue; fi
        if ! remove_port "$p"; then echo "$ME: could not remove port $p" >&2; rc=1; continue; fi
        echo "Removed: $what"
    done
    if [ "$DRY" -ne 1 ]; then
        AFTER="$(mappings)" || die "cannot read the tailscale config back"
        for p in $LIST; do
            [ -z "$(field "$AFTER" "$p" 2)" ] || { echo "$ME: port $p is still mapped; check: $ME status" >&2; rc=1; }
        done
    fi
    exit $rc
    ;;
esac
