#!/usr/bin/env bash
# Start AutoDub API server in WSL, probe it, then stop it.
set -uo pipefail
source /root/autodub-venv/bin/activate
cd /root/autodub

PORT="${1:-8123}"
LOG="/tmp/autodub_serve_${PORT}.log"

echo "=== starting: autodub serve --host 127.0.0.1 --port ${PORT} ==="
nohup autodub serve --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
SRV_PID=$!

# wait for readiness
ready=0
for i in $(seq 1 30); do
  sleep 1
  if curl -sf "http://127.0.0.1:${PORT}/v1/health" >/tmp/autodub_health.json 2>/dev/null; then
    ready=1
    break
  fi
done

echo "=== /v1/health ==="
if [ "$ready" = "1" ]; then
  cat /tmp/autodub_health.json; echo
else
  echo "SERVER DID NOT BECOME READY"; tail -n 40 "$LOG"
fi

echo "=== /v1/models (first 300 chars) ==="
curl -sf "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | head -c 300; echo
echo "=== / (root UI) status ==="
curl -s -o /dev/null -w "HTTP %{http_code}\n" "http://127.0.0.1:${PORT}/"

kill "$SRV_PID" 2>/dev/null
wait "$SRV_PID" 2>/dev/null
echo "SERVE_TEST_DONE pid=$SRV_PID ready=$ready"
