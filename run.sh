#!/usr/bin/env bash
# Run the runner on the host (fast path on Apple Silicon: Laya uses MPS; on Linux+NVIDIA: CUDA).
#   ./run.sh                          # local ScyllaDB from docker compose
#   SCYLLA_HOSTS=node-0.xxx.cloud.scylladb.com SCYLLA_USER=scylla SCYLLA_PASSWORD=... \
#     SCYLLA_DC=AWS_US_EAST_1 SCYLLA_RF=3 ./run.sh          # ScyllaDB Cloud
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  uv venv -q .venv --python 3.12 2>/dev/null || python3 -m venv .venv
  .venv/bin/python -m pip install -q -r requirements.txt 2>/dev/null || uv pip install -q --python .venv/bin/python -r requirements.txt
fi
# Build the Rust game worker if a Rust toolchain is available (no-op when up to date);
# without it, the runner falls back to the Python worker.
if command -v cargo >/dev/null; then
  cargo build --release --quiet --manifest-path worker-rs/Cargo.toml
fi
exec .venv/bin/python -m loop.runner
