#!/usr/bin/env bash
# Wait for the clone dub to finish, then report the outcome.
LOG=/root/ov_run3.log
for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40; do
  if ! pgrep -f "autodub.cli run" > /dev/null; then
    echo FINISHED
    break
  fi
  sleep 15
done
echo "=== markers ==="
grep -aE "Completed!|Traceback|Stage 9 prosody complete" "$LOG" | tail -5
echo "=== still running? ==="
pgrep -af "autodub.cli run" > /dev/null && echo STILL_RUNNING || echo NOT_RUNNING
