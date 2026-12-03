# Shared by the demo scripts: repo paths, ScyllaDB settings, the :8048 port check.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEMO=$REPO/demo
LOGS=$DEMO/logs
mkdir -p "$LOGS"
if [ -f "$DEMO/env.sh" ]; then
  . "$DEMO/env.sh"
elif [ -z "${SCYLLA_HOSTS:-}" ]; then
  echo "no demo/env.sh: cp demo/env.example.sh demo/env.sh and fill in your cluster" >&2
  exit 1
fi
# ScyllaDB Cloud doesn't expose its metrics port (9180) to clients: no server-side latency panel.
export SCYLLA_METRICS_URL=${SCYLLA_METRICS_URL:-none}
IMAGE=${IMAGE:-g2048-runner:latest}
ip() { hostname -I 2>/dev/null | awk '{print $1}' || echo localhost; }

# The three demos share the dashboard port; each script stops the others first.
stop_ntuple() {
  for c in g2048-ntuple-py g2048-ntuple-rs; do
    docker rm -f "$c" >/dev/null 2>&1 && echo "stopped $c" || true
  done
}
stop_arena() {
  [ -f "$LOGS/arena.pid" ] || return 0
  local pid; pid=$(cat "$LOGS/arena.pid")
  if kill "$pid" 2>/dev/null; then
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    echo "stopped arena"
  fi
  rm -f "$LOGS/arena.pid"
}
need_image() {
  docker image inspect "$IMAGE" >/dev/null 2>&1 && return 0
  echo "no $IMAGE image: build it with  docker build -t g2048-runner $REPO" >&2
  exit 1
}
