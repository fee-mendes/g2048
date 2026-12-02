#!/bin/bash
# Replay one arena game by its number (the "game N" on the dashboard is its seed: same seed,
# same tile spawns, and the player is deterministic). Second dashboard on :8049, one game in
# the spotlight; the main arena keeps running.
#   demo/arena-replay.sh 4977          replay game 4977 at 150 ms per move
#   DELAY=50 demo/arena-replay.sh 4977 faster (0-2000 ms; also adjustable on the dashboard)
#   demo/arena-replay.sh stop | logs
# After the game ends it moves on to the next seed; stop it when you're done.
set -euo pipefail
. "$(dirname "$0")/common.sh"
PIDF=$LOGS/replay.pid
PORT=${PORT:-8049}
stop_replay() {
  [ -f "$PIDF" ] && kill "$(cat "$PIDF")" 2>/dev/null && echo "stopped replay" || echo "not running"
  rm -f "$PIDF"
}
case "${1:-}" in
  ""|-h|--help) sed -n 2,9p "$0"; exit 0 ;;
  stop) stop_replay; exit 0 ;;
  logs) exec tail -f "$LOGS/replay.err" ;;
esac
SEED=$1
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "usage: $0 <game number> | stop | logs"; exit 1; }
[ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null && stop_replay
cd "$REPO"
GAMES=1 MAX_GAMES=1 SPOTLIGHT_GAMES=1 FIRST_SEED="$SEED" SPOTLIGHT_DELAY_MS="${DELAY:-150}" PORT="$PORT" \
  nohup worker-rs/target/release/arena > "$LOGS/replay.out" 2> "$LOGS/replay.err" &
echo $! > "$PIDF"
for _ in $(seq 1 60); do
  if grep -q "dashboard on" "$LOGS/replay.err" 2>/dev/null; then
    echo "replaying game $SEED: http://$(ip):$PORT   (demo/arena-replay.sh stop)"
    exit 0
  fi
  kill -0 "$(cat "$PIDF")" 2>/dev/null || { echo "replay exited:"; tail -5 "$LOGS/replay.err"; rm -f "$PIDF"; exit 1; }
  sleep 0.5
done
echo "replay is starting: demo/arena-replay.sh logs"
