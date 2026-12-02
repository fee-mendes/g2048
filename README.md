# 2048 decision loops on ScyllaDB

Bots play 2048 and keep everything they know in ScyllaDB. Every move is a chain of
database reads, so read latency sets the pace of the game. The repo has two demos:

1. **A live-learning loop** (Python vs Rust). Many games share one **n-tuple network**: a
   table of small cell patterns with learned weights, each pattern a single-row ScyllaDB
   counter. Every move reads the weights of the patterns on the candidate boards. Every move
   also learns, by adding TD increments to those counters. The same loop runs in a Python
   worker and in a Rust worker
   ([scylla-rust-driver](https://github.com/scylladb/scylla-rust-driver)), behind the same
   live dashboard, so you can compare them directly.
2. **The 65536 arena.** A player that reaches the 65536 tile more often than the best
   published 2048 AI. All of its knowledge sits in ScyllaDB: a trained n-tuple network,
   macroxue's lookup tables and 214.6 billion exactly solved endgame positions. It runs as
   one stateless binary with a live dashboard.

## Results

**65536 tile** ([docs/65k.md](docs/65k.md), [docs/scylla.md](docs/scylla.md)):

| player | games | reach 65536 |
|---|---|---|
| macroxue/2048-ai, best published (depth 8) | 1,000 | 3.5% |
| **our player: macroxue's search + semi-free L11 endgame table** | 2,000 | **4.70% ± 0.47** |
| arena: same, n-tuple network instead of search until 16384, knowledge in ScyllaDB | 1,000 | 3.9% ± 1.2 |

The arena on ScyllaDB Cloud (3 nodes, RF=3) with one 16-core client:

| games | moves/s | ScyllaDB reads/s | client read p50 / p99 |
|---|---|---|---|
| 12 | ~6,050 | 1.86 M | ~1.0 / ~2.0 ms |
| 32 | ~10,800 | 3.5 M (peak 4.2 M) | ~2.2 / ~5.9 ms |

At 32 games the server answered with p99 under 3 ms. The client was the limit: the
depth-7 search (the only phase no stored knowledge covers) uses up its CPU.

**Python vs Rust, same loop** (1-ply, every decision reads its ~80 weights from ScyllaDB):

| worker | decisions/s | client read p99 | ScyllaDB's own read p99 |
|---|---|---|---|
| Python, 6 processes, 60 games (laptop) | ~450 | ~190 ms | ~7 ms |
| Python, 8 processes, 60 games (ScyllaDB Cloud) | ~190 | 100–250 ms | – |
| **Rust, 1 process, 8 games (laptop)** | **1,185** | **4.4 ms** | 1.6 ms |

Python's requests queue inside the client (one process tops out at a few thousand requests
per second), so its latency is mostly client time. The Rust worker keeps up with the
database. On the laptop the Rust worker peaked at ~1.5k decisions/s at 16–32 games, where
the 4-shard ScyllaDB node sharing the machine became the limit.

**Learning live, from empty memory** (Rust worker, 12 games, 15 minutes each, laptop):

| | 1-ply, every decision reads ScyllaDB | 2-ply + 1 s weight cache |
|---|---|---|
| games played | 3,174 | 3,734 |
| avg score, last 500 games | 7,227 | **14,923** (still rising) |
| last 1,000 games reaching 1024 / 2048 | 23% / 0.1% | **57% / 17%** |
| decisions/s | 1.1–1.5k | ~2.7k |
| ScyllaDB reads/s / counter writes/s | 90–125k / 12k | 30–33k / 22k |

**Trained offline, then imported** (4 × 6-cell patterns, `train`, all cores, no database):

| network | lookahead | 8192 | 16384 |
|---|---|---|---|
| 1.2 M training games (~35 min, laptop) | 2-ply | 92.5% | 29.0% |
| 1.2 M training games | 3-ply | 100% | 45.0% |
| **16 M games with a decaying learning rate (`w6.bin`, ~3 h on 16 cores)** | 2-ply | 98.7% | **87.5%** |

Imported into `g2048.ntuple`, the live loop plays at that level from the first game and
keeps learning. On the laptop, at 2-ply, the first 7 games averaged 210,591 points.

## The webinar flow

Run from the repo root once [setup](#setup) is done. All three demos serve their dashboard
on `:8048`, and each script stops whichever other demo is running.

```bash
# ScyllaDB connection (once): fill in your cluster
cp demo/env.example.sh demo/env.sh && chmod 600 demo/env.sh && $EDITOR demo/env.sh

# 1. Python n-tuple worker, 1-ply: watch decisions/s and the client vs server read p99
demo/ntuple-py.sh
demo/ntuple-py.sh stop

# 2. The same loop in Rust, 1-ply, from the same table
demo/ntuple-rust.sh

# 3. Rust, 2-ply expectimax (~600 weights per decision, through a 1 s weight cache)
SEARCH_DEPTH=2 demo/ntuple-rust.sh

# 4. Load an offline-trained network into g2048.ntuple (TRUNCATE + ~20 M counters)
. demo/env.sh && worker-rs/target/release/train import --weights /path/to/w6.bin

# 5. Play with it (it keeps learning; 4x6 patterns, smaller steps for a trained network)
CONCURRENT_GAMES=32 TUPLES=4x6 ALPHA=0.01 SEARCH_DEPTH=2 demo/ntuple-rust.sh

# 6. The 65536 arena (tables loaded first: see "Build and load the tables")
demo/arena.sh                    # GAMES=32 demo/arena.sh; demo/arena.sh logs | stop
demo/arena-replay.sh 4977        # replay one game by its number on :8049

# cqlsh, if needed
. demo/env.sh && cqlsh "${SCYLLA_HOSTS%%,*}" -u "$SCYLLA_USER" -p "$SCYLLA_PASSWORD"
```

To reset the live loop's memory, press *Reset memory* on the dashboard, or run
`python -m scripts.reset` (truncates `g2048.ntuple`).

## Setup

You need Docker, a Rust toolchain (1.92+), and ScyllaDB 2026.3+: counter tables on
tablets need it. ScyllaDB Cloud works, or a local node from `docker compose`.

```bash
cargo build --release --manifest-path worker-rs/Cargo.toml   # worker, train, arena, endgame, loaders
docker build -t g2048-runner .                               # dashboard + Python worker image
```

The `demo/` scripts run the dashboard image with the repo's `loop/`, `engine/` and `web/`
mounted, and the host's Rust build. After code changes you only need to rebuild the Rust
binaries; the image needs a rebuild only when `requirements.txt` changes. The runner
creates the `g2048` keyspace and its table on first start, with `SCYLLA_RF` replicas.

**Everything local, one command** (ScyllaDB, the runner with the Rust worker at 2-ply,
Prometheus, Grafana):

```bash
docker compose up -d          # dashboard http://localhost:8048, Grafana http://localhost:3001
./run.sh                      # or: the runner on the host (creates .venv, builds the worker)
```

## How the live loop works

```
for each legal move m:   after_m, gain_m = slide(board, m)             deterministic, no random tile
k-ply (SEARCH_DEPTH):    for every tile spawn s after m (each empty cell x {2: 90%, 4: 10%})
                         and every reply r: after_mr, gain_mr = slide(spawned board, r)
weights:                 the patterns of all those boards, read concurrently (1-ply ~80, 2-ply ~600):
                         SELECT weight FROM ntuple WHERE tuple = ? AND pattern = ?
                         (with WEIGHT_TTL_MS > 0, through a per-worker cache of that age)
value:                   V(board) = sum of its 32 patterns' weights / 1000
policy:                  argmax gain_m + expectimax value of after_m  (EPSILON: random move rate)
learn (TD(0)):           the previous afterstate's patterns get
                         α/32 · (gain_m + V(after_m) − V(previous)) · 1000   each; at game over, target 0
write:                   increments averaged per pattern, flushed every 100 ms:
                         UPDATE ntuple SET weight = weight + ? WHERE tuple = ? AND pattern = ?
```

```sql
CREATE TABLE g2048.ntuple (
  tuple   tinyint,   -- which cell shape
  pattern int,       -- the exact tile exponents in those cells, 4 bits each
  weight  counter,   -- round(weight * 1000)
  PRIMARY KEY ((tuple, pattern))
);
```

A pattern is what a small group of cells holds, with exact tile values: the top row reads
`2 8 64 512`. Each shape is read in all 8 rotations and mirror images, so a board has 32
patterns, and symmetric boards get the same value. Patterns repeat across games all the
time, so memory fills quickly. Every learning step is an addition, which is why the
weights can be ScyllaDB counters. Every read and write touches one single-row partition.
With empty memory every value is 0, so play starts out greedy on points.

**Concurrent learning needs averaged updates.** Concurrent games read slightly stale
weights, so many of them push the same correction for the same popular pattern. If those
corrections were summed, the step size would grow with the number of games, and learning
diverges: the first live run overflowed 64-bit counters. Each worker therefore writes
the average correction per pattern, divided by min(workers, its own games that touched
the pattern), counted min(touches, `LEARN_CAP`) times. `scripts/sim_ntuple_concurrent.py`
reproduces this (3,000 simulated games, 60 games on 6 writers):

| increments per pattern | avg score | 1024 / 2048 |
|---|---|---|
| summed | 1,322 | diverged |
| averaged, ÷ workers | 10,627 | 38% / 1% |
| **averaged, ÷ min(workers, local touches) (used)** | **17,612** | 56% / **24%** |

**Rust and Python are the same worker.** `worker-rs/` mirrors `loop/worker.py`: game
engine, patterns, policy, search, TD and flushing. Both speak the same JSON-lines protocol
to the Python main process (dashboard and metrics). `worker-rs/tests/parity.rs` checks the
Rust code against values generated from the Python code (`scripts/gen_rust_vectors.py`):
slides, scores, pattern encodings, TD increments, flush steps, latency buckets and search
values.

**Designs that didn't learn** (offline simulators, `scripts/simulate.py`, `sim_ntuple.py`):

| memory | avg score | reached 1024 / 2048 |
|---|---|---|
| random legal moves | ≈1,100 | 0% / 0% |
| (exact board, move) → average outcome | 1,100 | nothing learned: boards never repeat |
| afterstate, coarse board key | 5,046 | 6% / 0% |
| n-tuple, average outcome per pattern | 3,870 | 1.3% / 0% |
| **n-tuple TD, 4 × 4-cell (live default)** | **23,683** | 37% / **45%** |

## How the arena works

Each move goes to the first source that covers the board (`worker-rs/src/bin/arena.rs`):

| phase | decided by | served by |
|---|---|---|
| until the first 16384 | n-tuple network `early`, 2-ply | ScyllaDB: ~950 weights per move, one concurrent batch |
| 32768…4096 + 2048 in the corner layout | exact L11 endgame table | ScyllaDB: ≤4 block reads |
| a macroxue formation | macroxue's lookup tables | ScyllaDB: ≤8 entries, one batch |
| large tiles in a tabled chain shape | chain table, near-ties split by depth-3 search | ScyllaDB: ≤4 block reads |
| everything else | macroxue's search, depth 7 | client CPU, ~3.4 ms per move |

The player keeps nothing between moves and never computes a table entry; whatever isn't
stored goes to the search. One row per endgame position would be 214.6 billion rows. The
table is stored instead as 8 KB blocks of 1,024 positions: 210 million rows, still one
read per lookup. Layout, loading and measurements are in [docs/scylla.md](docs/scylla.md).

`arena` environment: `GAMES` (12), `DEPTH` (7), `DEPTH_AFTER` (`11,3`), `NETWORK` (`early`;
empty = search from the start), `NETWORK_UNTIL` (14 = 16384), `SPOTLIGHT_GAMES`, `PORT`,
`FIRST_SEED` (a game's number is its seed, so any game can be replayed).

## Train the models and build the tables

Everything below is `worker-rs/target/release/<tool>`. None of these tools needs a
database until the load step.

**1. The n-tuple network** (`train`: TD(0) on afterstates, all cores, ~8 M moves/s on 16
cores):

```bash
train train --tuples 4x6 --games 4000000 --alpha 0.1 --out w0.bin
# then 2 M-game chunks with a decaying learning rate (4.0 M -> 16 M games: 74.8% -> 87.5% at 16384)
k=0; for a in 0.1 0.05 0.05 0.02 0.02 0.01; do
  train train --init w$k.bin --games 2000000 --alpha $a --out w$((k+1)).bin; k=$((k+1))
done
train eval --weights w6.bin --depth 2 --games 1000    # rate of reaching each tile
```

`--save-every N` writes checkpoints, and `--init` resumes from one. The 4 × 4-cell set
(`--tuples 4x4`) is what the live loop learns from scratch.

Use the network in two places:
- **The live loop:** `train import --weights w6.bin` truncates `g2048.ntuple` and writes
  the weights as counters. Then run with `TUPLES=4x6`.
- **The arena:** `endgame-load --ntuple early w6.bin` (part of `demo/load-tables.sh`).

**2. macroxue's lookup tables** (`tuple_moves.10a`, `tuple_moves.11b`, 16 GB):
[macroxue/2048-ai](https://github.com/macroxue/2048-ai)'s `2048b` writes them as it plays
(`2048b -d3 3016`, ~15 min). `xue` (our port) reads the same files.

**3. The semi-free L11 endgame table** (214.6 billion positions, 1.6 TB, `endgame`):

```bash
endgame --layout "0 0 0 0 0 0 0 0 0 0 12 13 0 0 14 15" --extra "13:11,7:11" --big 12 \
  --mode fixed --budget 96 --max-sum 66560 --compact -v --out /data/tables/l11semi
```

`--budget` is the RAM in GB the solver may use before it streams layers to disk.

**4. The chain tables** (15 tables, ~250 billion positions, ~2.3 TB):

```bash
OUT=/data/tables/chain scripts/build_chain_tables.sh
```

**5. Load everything into ScyllaDB** (keyspace `g2048_endgame`, one tool, `endgame-load`):

```bash
TABLES=/data/tables demo/load-tables.sh   # expects macroxue/, ntuple/w6.bin, l11semi/, chain/
. demo/env.sh && worker-rs/target/release/endgame-load /data/tables/l11semi --verify 10000
```

On ScyllaDB Cloud the L11 table took 2 h 41 min to load. It was bound by reading the files
from EBS (~170 MB/s), not by ScyllaDB. On a local NVMe node it took 1 h 38 min (36 M
positions/s). A table counts as present only once its `complete` flag is written, and the
loader writes that last.

To check the player without the database, use `xue`, the offline player (macroxue's port,
3–4.5× faster than their C++):

```bash
xue -d7 --depth-after 11,3 --stop-win -i 2000 --threads 16 \
    --endgame /data/tables/l11semi --tables /data/tables/macroxue 6001   # the 4.70% run
```

## Load testing and production hosts

- `scripts/loadtest.py 8,16,32,64 60` steps up concurrency and prints throughput and
  p50/p99 (client and ScyllaDB) per step. `scripts/record.py` + `scripts/summarize.py`
  record a whole run.
- `deploy/docker-compose.prod.yml` sets up a dedicated host. It runs ScyllaDB in
  production mode, pinned to its own cores, with host networking, its data on XFS/NVMe
  (`deploy/host-setup.sh`), and the runner on the remaining cores. Its defaults are sized
  for an AWS i8g.4xlarge. It also has an `arena` profile.
- `deploy/docker-compose.loadgen.yml` runs extra game workers on other instances, pointed
  at one ScyllaDB host (`SCYLLA_HOSTS=<ip> TOTAL_WRITERS=<processes on all hosts>`).
- To make ScyllaDB work hardest, have every decision read it: `SEARCH_DEPTH=1
  WEIGHT_TTL_MS=0`.

## Configuration (live loop)

| env | default | |
|---|---|---|
| `SCYLLA_HOSTS` | `127.0.0.1` | comma-separated contact points |
| `SCYLLA_USER` / `SCYLLA_PASSWORD` | – | credentials (ScyllaDB Cloud) |
| `SCYLLA_DC` | – | local datacenter, e.g. `AWS_US_EAST_1` |
| `SCYLLA_RF` | `1` | replication factor when creating keyspaces |
| `SCYLLA_CL` | `LOCAL_ONE` | consistency level for reads and counter writes |
| `SCYLLA_METRICS_URL` | `:9180` of a single local host | ScyllaDB's metrics, for the server-side latency panel; `none` = off |
| `WORKER` | `rust` if built, else `python` | game worker |
| `CONCURRENT_GAMES` | `12` (Rust), `60` (Python) | games in flight, split across worker processes |
| `RUNNER_PROCS` | `1` (Rust), `cpu_count/2` up to 8 (Python) | worker processes |
| `SEARCH_DEPTH` | `2` (Rust), `1` (Python) | 1 = greedy on pattern values, 2–4 = expectimax |
| `WEIGHT_TTL_MS` | `1000` (Rust) | per-worker weight cache; `0` = read every weight every decision |
| `TUPLES` | `4x4` | pattern set: `4x4` or `4x6` (stronger, 20× more rows) |
| `ALPHA` | `0.1` | TD step size (divided by the 32 patterns) |
| `EPSILON` | `0` | random-move rate |
| `WEIGHT_SCALE` / `FLUSH_MS` / `LEARN_CAP` | `1000` / `100` / `16` | counter scale, flush interval, step cap (see above) |
| `WRITE_CONCURRENCY` | `128` | in-flight counter updates per worker |
| `SCYLLA_CONNECTIONS_PER_SHARD` | `1` | Rust worker connections per shard |
| `TOTAL_WRITERS` | `RUNNER_PROCS` | worker processes writing increments across all hosts |
| `SPOTLIGHT_GAMES` / `SPOTLIGHT_DELAY_MS` | `6` / `25` | games shown on the dashboard, per-move delay (also live on the dashboard) |
| `PORT` | `8048` | dashboard, websocket and `/metrics` |

## Layout

```
demo/        the webinar scripts: ntuple-py.sh, ntuple-rust.sh, arena.sh, arena-replay.sh, load-tables.sh
worker-rs/   Rust: live worker (main.rs, worker, policy, search, memory), arena, xue (macroxue port),
             endgame (exact solver) + endgame_db, train (offline network), endgame-load, rtdp
loop/        Python main process (runner.py: dashboard, metrics) and the Python worker
engine/      Python game rules, symmetries, n-tuple patterns
web/         index.html (live loop dashboard), arena.html (arena dashboard)
scripts/     simulators, search_bench, loadtest/record/summarize, reset, build_chain_tables.sh
schema/      schema.cql (the runner applies it)
dashboards/  Grafana + Prometheus provisioning
docs/        65k.md (the 65536 player), scylla.md (the arena on ScyllaDB), slides/
```

```bash
python -m pytest tests                                       # Python
cargo test --release --manifest-path worker-rs/Cargo.toml    # Rust, incl. parity with Python
```

Parts of `worker-rs` derive from [macroxue/2048-ai](https://github.com/macroxue/2048-ai),
licensed GPL-3.0.
