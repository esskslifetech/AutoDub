#!/usr/bin/env bash
# Repair WSL2 DNS: disable WSL auto-generated resolv.conf and pin public resolvers.
# Run as root, THEN `wsl --shutdown` from Windows so the setting takes effect.
set -euo pipefail

CONF=/etc/wsl.conf
touch "$CONF"

if grep -qi '^[[:space:]]*generateResolvConf' "$CONF"; then
  sed -i 's/^[[:space:]]*generateResolvConf.*/generateResolvConf = false/I' "$CONF"
elif grep -q '^\[network\]' "$CONF"; then
  sed -i '/^\[network\]/a generateResolvConf = false' "$CONF"
else
  printf '\n[network]\ngenerateResolvConf = false\n' >> "$CONF"
fi

# Replace (possibly symlinked) resolv.conf with a real file using reachable DNS.
rm -f /etc/resolv.conf
printf 'nameserver 8.8.8.8\nnameserver 1.1.1.1\noptions edns0 trust-ad\n' > /etc/resolv.conf
chmod 644 /etc/resolv.conf

echo "===== /etc/resolv.conf ====="
cat /etc/resolv.conf
echo "===== /etc/wsl.conf ====="
cat "$CONF"
