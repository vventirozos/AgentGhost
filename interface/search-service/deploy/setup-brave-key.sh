#!/bin/bash
# Stores the Brave API key on this machine. The key is read hidden, so it never lands in shell history,
# in a process listing or in a chat transcript. Run in a real terminal on the service machine, then
# restart the service (the key is read once, at start).
set -eu
KEY_FILE="$HOME/Data/AI/.brave_api_key"
read -r -s -p "Brave API key (hidden): " key; echo
[ -n "$key" ] || { echo "no key given; nothing changed" >&2; exit 1; }
umask 077
printf '%s\n' "$key" > "$KEY_FILE"
chmod 600 "$KEY_FILE"   # umask only covers a file this run created
# what the old key's month looked like says nothing about this one
rm -f "$HOME/Data/AI/search-service/data/quota.json"
echo "Saved. Restart: sudo launchctl kickstart -k system/com.local.search-service"
