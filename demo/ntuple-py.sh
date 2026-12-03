#!/bin/bash
# Python n-tuple worker, 1-ply (dashboard on :8048). Every decision reads its ~80 pattern
# weights from g2048.ntuple and learns with counter updates, all from Python processes.
#   demo/ntuple-py.sh           start (stops the other demos first)
#   demo/ntuple-py.sh stop      stop
#   demo/ntuple-py.sh logs      follow the logs
# CONCURRENT_GAMES (60), TUPLES (4x4), ALPHA (0.1).
set -euo pipefail
. "$(dirname "$0")/common.sh"
NAME=g2048-ntuple-py
case "${1:-start}" in
  stop) docker rm -f "$NAME" >/dev/null 2>&1 && echo "stopped" || echo "not running"; exit 0 ;;
  logs) exec docker logs -f "$NAME" ;;
esac
need_image; stop_ntuple; stop_arena
docker run -d --name "$NAME" --network host \
  -e SCYLLA_HOSTS -e SCYLLA_USER -e SCYLLA_PASSWORD -e SCYLLA_DC -e SCYLLA_RF -e SCYLLA_METRICS_URL \
  -e WORKER=python -e CONCURRENT_GAMES="${CONCURRENT_GAMES:-60}" \
  -e TUPLES="${TUPLES:-4x4}" -e ALPHA="${ALPHA:-0.1}" \
  -v "$REPO/loop:/app/loop:ro" -v "$REPO/engine:/app/engine:ro" \
  -v "$REPO/web:/app/web:ro" -v "$REPO/scripts:/app/scripts:ro" \
  "$IMAGE" >/dev/null
echo "started $NAME: dashboard on http://$(ip):8048   (demo/ntuple-py.sh logs | stop)"
