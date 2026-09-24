#!/usr/bin/env bash
# One-time preparation of a Linux host for deploy/docker-compose.prod.yml. Run as root.
set -euo pipefail
DATA=${SCYLLA_DATA:-/var/lib/scylla}

# ScyllaDB uses Linux AIO: one context per shard needs a large aio-max-nr.
sysctl -w fs.aio-max-nr=1048576
grep -q '^fs.aio-max-nr' /etc/sysctl.conf || echo 'fs.aio-max-nr = 1048576' >> /etc/sysctl.conf

# Optional: format + mount a local NVMe drive (e.g. i8g instance store) as XFS for ScyllaDB.
# DESTROYS the drive's contents, so it only runs when you name the device:
#   sudo FORMAT_NVME=/dev/nvme1n1 deploy/host-setup.sh      (lsblk shows the device)
# Instance-store data is lost when the instance stops; fine for a demo memory.
if [ -n "${FORMAT_NVME:-}" ]; then
  mkfs.xfs -f "$FORMAT_NVME"
  mkdir -p "$DATA"
  mount -o noatime "$FORMAT_NVME" "$DATA"
  echo "Formatted $FORMAT_NVME as XFS, mounted on $DATA"
fi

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
  echo "No NVIDIA GPU: Laya runs on CPU (the default in deploy/docker-compose.prod.yml)."
fi
echo "Architecture: $(uname -m)"
nproc; free -g | head -2
echo "Host ready. Size SCYLLA_SMP / SCYLLA_CPUSET / SCYLLA_MEMORY / RUNNER_CPUSET to this machine."
