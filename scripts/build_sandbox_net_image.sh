#!/bin/sh
# Build ghost-sandbox-net:1 (the sandbox's network sidecar image, §4XC) with every
# package fetched OVER TOR: the build container joins the network namespace of a
# running sidecar (whose rules send all TCP to Tor), installs the packages from
# Debian's signed archive, and is committed. Needs one running sidecar
# (docker ps --filter label=ghost.role=net-sidecar). With none, use the direct
# build in sandbox/Dockerfile.net.
set -eu
TAG="${1:-ghost-sandbox-net:1}"
SIDE="$(docker ps --filter label=ghost.role=net-sidecar --format '{{.Names}}' | head -1)"
if [ -z "$SIDE" ]; then
  echo "no running network sidecar to build through; see sandbox/Dockerfile.net for the direct build" >&2
  exit 2
fi
NAME="ghost-net-image-build-$$"
docker run --name "$NAME" --network "container:$SIDE" --entrypoint sh debian:stable-slim -c \
  'export DEBIAN_FRONTEND=noninteractive; apt-get update -q && apt-get install -y -q --no-install-recommends tor iptables util-linux curl ca-certificates procps && apt-get clean && rm -rf /var/lib/apt/lists/*'
docker commit --change 'ENTRYPOINT []' --change 'CMD ["/bin/sh"]' --change 'LABEL ghost.role=net-sidecar-image' "$NAME" "$TAG"
docker rm "$NAME" >/dev/null
echo "built $TAG through $SIDE"
