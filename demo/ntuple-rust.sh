#!/bin/bash
# Rust n-tuple worker (dashboard on :8048), same memory and learning as ntuple-py.sh.
# Default 1-ply with no weight cache: every decision reads its ~80 patterns from ScyllaDB,
# exactly like the Python worker, for a like-for-like comparison.
#   demo/ntuple-rust.sh                  start (stops the other demos first)
#   SEARCH_DEPTH=2 demo/ntuple-rust.sh   2-ply expectimax (~600 patterns per decision, through
#                                        a 1 s per-worker weight cache, WEIGHT_TTL_MS=1000)
#   demo/ntuple-rust.sh stop | logs
# CONCURRENT_GAMES (60), TUPLES (4x4; 4x6 after `train import`), ALPHA (0.1), SEARCH_DEPTH (1-4).
# Uses the host build of the worker:  cargo build --release --manifest-path worker-rs/Cargo.toml
set -euo pipefail
. "$(dirname "$0")/common.sh"
NAME=g2048-ntuple-rs
case "${1:-start}" in
  stop) docker rm -f "$NAME" >/dev/null 2>&1 && echo "stopped" || echo "not running"; exit 0 ;;
  logs) exec docker logs -f "$NAME" ;;
esac
WORKER_BIN=$REPO/worker-rs/target/release/g2048-worker
[ -x "$WORKER_BIN" ] || { echo "no worker build: cargo build --release --manifest-path $REPO/worker-rs/Cargo.toml"; exit 1; }
DEPTH=${SEARCH_DEPTH:-1}
if [ "$DEPTH" -gt 1 ]; then TTL=${WEIGHT_TTL_MS:-1000}; else TTL=${WEIGHT_TTL_MS:-0}; fi
need_image; stop_ntuple; stop_arena
docker run -d --name "$NAME" --network host \
  -e SCYLLA_HOSTS -e SCYLLA_USER -e SCYLLA_PASSWORD -e SCYLLA_DC -e SCYLLA_RF -e SCYLLA_METRICS_URL \
  -e WORKER=rust -e SEARCH_DEPTH="$DEPTH" -e WEIGHT_TTL_MS="$TTL" \
  -e CONCURRENT_GAMES="${CONCURRENT_GAMES:-60}" -e TUPLES="${TUPLES:-4x4}" -e ALPHA="${ALPHA:-0.1}" \
  -v "$REPO/loop:/app/loop:ro" -v "$REPO/engine:/app/engine:ro" -v "$REPO/web:/app/web:ro" \
  -v "$WORKER_BIN:/app/worker-rs/target/release/g2048-worker:ro" \
  "$IMAGE" >/dev/null
echo "started $NAME: dashboard on http://$(ip):8048, ${TUPLES:-4x4}, ${DEPTH}-ply, cache ${TTL} ms, alpha ${ALPHA:-0.1}   (demo/ntuple-rust.sh logs | stop)"
