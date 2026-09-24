#!/usr/bin/env bash
# One-time preparation of a Linux host for deploy/docker-compose.prod.yml. Run as root.
set -euo pipefail
DATA=${SCYLLA_DATA:-/var/lib/scylla}

# ScyllaDB uses Linux AIO: one context per shard needs a large aio-max-nr.
sysctl -w fs.aio-max-nr=1048576
grep -q '^fs.aio-max-nr' /etc/sysctl.conf || echo 'fs.aio-max-nr = 1048576' >> /etc/sysctl.conf

mkdir -p "$DATA"
fstype=$(stat -f -c %T "$DATA")
if [ "$fstype" != "xfs" ]; then
  echo "WARNING: $DATA is on $fstype; ScyllaDB wants XFS (ideally on NVMe) in production mode."
fi

command -v docker >/dev/null || { echo "Docker is not installed"; exit 1; }
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  docker info 2>/dev/null | grep -qi nvidia || echo "WARNING: NVIDIA container toolkit not configured for Docker"
else
  echo "No NVIDIA GPU found: set LAYA_DEVICE=cpu and TORCH_INDEX=https://download.pytorch.org/whl/cpu"
  echo "(Laya on CPU is ~10x slower; MEMORY=ntuple barely needs Laya.)"
fi
nproc; free -g | head -2
echo "Host ready. Size SCYLLA_SMP / SCYLLA_CPUSET / SCYLLA_MEMORY / RUNNER_CPUSET to this machine."
