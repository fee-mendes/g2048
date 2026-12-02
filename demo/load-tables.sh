#!/bin/bash
# Load the arena's knowledge into ScyllaDB (keyspace g2048_endgame), from the files built as in
# the README. TABLES is the directory holding them:
#   $TABLES/macroxue/tuple_moves.10a, tuple_moves.11b   macroxue's lookup tables (16 GB)
#   $TABLES/ntuple/w6.bin                              the early-game n-tuple network
#   $TABLES/l11semi/                                   the semi-free L11 endgame table (1.6 TB)
#   $TABLES/chain/*_t*/                                chain tables (optional)
#   TABLES=/data/tables demo/load-tables.sh            (each part is skipped if missing)
# Writes at LOCAL_QUORUM. Re-running a part reloads it; check one with: endgame-load DIR --verify 1000
set -euo pipefail
. "$(dirname "$0")/common.sh"
: "${TABLES:?set TABLES to the directory holding the tables}"
L=$REPO/worker-rs/target/release/endgame-load
[ -x "$L" ] || { echo "no build: cargo build --release --manifest-path $REPO/worker-rs/Cargo.toml"; exit 1; }
export SCYLLA_CL=${SCYLLA_CL:-LOCAL_QUORUM}
run() { echo "$(date -Is) $*"; "$L" "$@" >> "$LOGS/load.out" 2>> "$LOGS/load.err"; }
for f in "$TABLES"/macroxue/tuple_moves.10a "$TABLES"/macroxue/tuple_moves.11b; do
  [ -f "$f" ] && run --tuples "$f"
done
[ -f "$TABLES/ntuple/w6.bin" ] && run --ntuple early "$TABLES/ntuple/w6.bin"
[ -d "$TABLES/l11semi" ] && run "$TABLES/l11semi"
for d in "$TABLES"/chain/*_t*/; do
  [ -f "$d/table" ] && run "${d%/}"
done
echo "$(date -Is) done (logs: $LOGS/load.out, load.err)"
