# ScyllaDB connection for the demo scripts. Copy to demo/env.sh (git-ignored) and fill in:
#   cp demo/env.example.sh demo/env.sh && chmod 600 demo/env.sh
# ScyllaDB Cloud: the cluster's "Connect" page lists the node addresses, user and password.
# Needs ScyllaDB 2026.3+ (counter tables on tablets).
export SCYLLA_HOSTS=node-0.xxxx.clusters.scylla.cloud,node-1.xxxx.clusters.scylla.cloud,node-2.xxxx.clusters.scylla.cloud
export SCYLLA_USER=scylla
export SCYLLA_PASSWORD=change-me
export SCYLLA_DC=AWS_US_EAST_1     # the cluster's datacenter name
export SCYLLA_RF=3                 # replication factor used when the keyspaces are created
# Local single node instead:  export SCYLLA_HOSTS=127.0.0.1 SCYLLA_RF=1  (and unset the rest)
