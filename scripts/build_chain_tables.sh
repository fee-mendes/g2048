#!/bin/bash
# Build the arena's chain tables (docs/scylla.md, "Chain tables") with worker-rs's `endgame`.
# A chain table anchors the large tiles (placeholders 32768, 16384, ... on SHAPE's cells, in
# that order; cell 0 = a corner) and solves building a twin of the smallest one, of rank T.
#   OUT=/data/tables/chain scripts/build_chain_tables.sh            all 15 tables (~250 bn positions,
#                                                                   ~2.3 TB, most of a day on 16 cores)
#   OUT=/data/tables/chain scripts/build_chain_tables.sh sq:0,1,4,5:6   one table: name:cells:T
# Each table goes to $OUT/<name>_t<T>; existing ones are skipped. Load them with demo/load-tables.sh.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
E=$REPO/worker-rs/target/release/endgame
OUT=${OUT:?set OUT to the output directory}
BUDGET=${BUDGET:-16}   # GB of RAM the solver may use before streaming layers to disk
[ -x "$E" ] || { echo "no build: cargo build --release --manifest-path $REPO/worker-rs/Cargo.toml"; exit 1; }
build() {  # name cells(comma) T
  local name=$1 cells=$2 T=$3
  local lay=(0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) r=15 sum=0 big=15
  for c in ${cells//,/ }; do lay[$c]=$r; sum=$((sum + (1 << r))); big=$r; r=$((r - 1)); done
  local d=$OUT/${name}_t$T
  [ -f "$d/table" ] && { echo "$name T=$T exists"; return; }
  rm -rf "$d"; mkdir -p "$d"
  "$E" --layout "${lay[*]}" --big $big --target $T --mode fixed --budget "$BUDGET" \
    --max-sum $((sum + (1 << (T + 1)))) --compact --out "$d" > "$d.out" 2> "$d.err"
  echo "$name cells=$cells target=$((1 << T)): $(grep -o 'states [0-9]*' "$d.out") disk $(du -sh "$d" | cut -f1)"
}
# The 15 tables the arena uses: 2x2 corner (sq), L of three, row of three, and 4-6 tile extensions.
ALL="c6:0,1,2,4,5,6:6 c5:0,1,2,4,5:6 c31:0,1,2,4:6 sq:0,1,4,5:6 c5:0,1,2,4,5:7 L:0,1,4:6 row:0,1,2:6
     c31:0,1,2,4:7 sq:0,1,4,5:7 L:0,1,4:7 row:0,1,2:7 sq:0,1,4,5:8 sq:0,1,4,5:9 sq:0,1,4,5:10 L:0,1,4:9"
mkdir -p "$OUT"
for spec in ${@:-$ALL}; do build ${spec//:/ }; done
