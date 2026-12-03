#!/bin/bash
# The 65536 arena (dashboard on :8048): n-tuple network until 16384, then macroxue's lookup
# tables, chain tables and search, then the L11 endgame table, all read from ScyllaDB.
# Load the tables first (README: "Build and load the tables").
#   demo/arena.sh             start (stops the other demos first)
#   GAMES=32 demo/arena.sh    32 concurrent games (default 12; also adjustable on the dashboard)
#   demo/arena.sh stop | logs
# Uses the host build:  cargo build --release --manifest-path worker-rs/Cargo.toml --bin arena
set -euo pipefail
. "$(dirname "$0")/common.sh"
case "${1:-start}" in
  stop) if [ -f "$LOGS/arena.pid" ]; then stop_arena; else echo "not running"; fi; exit 0 ;;
  logs) exec tail -f "$LOGS/arena.err" ;;
esac
BIN=$REPO/worker-rs/target/release/arena
[ -x "$BIN" ] || { echo "no arena build: cargo build --release --manifest-path $REPO/worker-rs/Cargo.toml --bin arena"; exit 1; }
stop_ntuple; stop_arena
export GAMES=${GAMES:-12} SPOTLIGHT_GAMES=${SPOTLIGHT_GAMES:-4}
cd "$REPO"
nohup "$BIN" > "$LOGS/arena.out" 2> "$LOGS/arena.err" &
echo $! > "$LOGS/arena.pid"
for _ in $(seq 1 60); do
  if grep -q "dashboard on" "$LOGS/arena.err" 2>/dev/null; then
    grep -E "endgame table|dashboard on" "$LOGS/arena.err" | sed 's/^/  /'
    echo "started arena ($GAMES games): dashboard on http://$(ip):8048   (demo/arena.sh logs | stop)"
    exit 0
  fi
  kill -0 "$(cat "$LOGS/arena.pid")" 2>/dev/null || { echo "arena exited:"; tail -5 "$LOGS/arena.err"; rm -f "$LOGS/arena.pid"; exit 1; }
  sleep 0.5
done
echo "arena is starting but hasn't opened the dashboard yet: demo/arena.sh logs"
