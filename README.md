# 2048 Decision Loop: Laya + ScyllaDB

Many bot games of 2048 each make a decision every turn, and all of them share
one memory in ScyllaDB. For each legal move, the bot works out the board that
move produces (the *afterstate*, before the random tile appears) and scores it
with an **n-tuple network**: the sum of learned weights of the small cell
patterns on that board, 32 of them, each a single-row counter in ScyllaDB. It
looks one step further (**2-ply expectimax**): for every tile that could spawn
next, what is the best reply worth? Then it plays the move with the best
expected value. After every move, the previous board's patterns get counter
increments that move their value toward what actually followed (TD learning).
While memory is still empty, [Laya](https://pypi.org/project/laya/), a fast
non-autoregressive decision model, makes the first moves. Laya can itself be
fine-tuned from what the memory learned.

Every game learns from every other game, live. The games run in a Rust worker
(scylla-rust-driver). The Python main process hosts Laya, the live dashboard
and metrics. You watch the bots go from random-level play to building 2048s:
live boards, scores, max tiles, and ScyllaDB reads, writes and latency.

![dashboard](docs/dashboard.png)

**65536 player on ScyllaDB:** a second demo plays for the 65536 tile with its knowledge
in ScyllaDB: an n-tuple network for the early game, macroxue's lookup tables and 214.6
billion solved endgame positions, with macroxue's search in between (3.9% of games reach
65536; 4.70% with search throughout, [docs/65k.md](docs/65k.md)). `arena`, dashboard on
:8048. See [docs/scylla.md](docs/scylla.md).

## Run it

```bash
docker compose up -d          # ScyllaDB 2026.3.1 + runner + Prometheus + Grafana
open http://localhost:8048    # live dashboard (games, scores, throughput, latency)
open http://localhost:3001    # Grafana (same story, from Prometheus)
```

**Apple Silicon / NVIDIA:** Laya runs on CPU inside Docker. For the GPU (MPS
on a Mac, CUDA on Linux), run the runner on the host instead:

```bash
docker compose up -d scylla prometheus grafana
./run.sh                      # creates .venv on first run
```

**ScyllaDB Cloud:** same runner, different environment (needs ScyllaDB 2026.3+,
for counters on tablets):

```bash
SCYLLA_HOSTS=node-0.aws-us-east-1.xxxx.clusters.scylla.cloud,node-1...,node-2... \
SCYLLA_USER=scylla SCYLLA_PASSWORD=... SCYLLA_DC=AWS_US_EAST_1 SCYLLA_RF=3 ./run.sh
```

**Bigger host:** see [Running on a production host](#running-on-a-production-host).

**Fresh demo:** press *Reset memory* in the dashboard, or run `.venv/bin/python -m scripts.reset`
(truncates `g2048.ntuple`, using the same environment variables).

## Running on a production host

`deploy/docker-compose.prod.yml` overrides the laptop setup for a dedicated
Linux host (x86-64 or ARM64). It hasn't been run on real hardware yet; the
merged config validates with `docker compose config`.
- **ScyllaDB** in production mode (no developer or overprovisioned mode),
  pinned to its own cores, with its memory size, host networking (no Docker
  NAT, so shard-aware routing works), and data on a host directory (XFS on NVMe).
- **The runner** (Rust worker + Laya on CPU) pinned to the remaining cores.
- Defaults are sized for an **AWS i8g.4xlarge** (Graviton4 ARM64, 16 cores,
  128 GiB, one local NVMe drive): ScyllaDB 8 cores / 64 GB, runner 8 cores.
  `deploy/docker-compose.gpu.yml` adds an NVIDIA GPU where there is one.

```bash
git clone <this repo> && cd g2048-decision-loop
lsblk                                                    # find the instance-store NVMe, e.g. nvme1n1
sudo FORMAT_NVME=/dev/nvme1n1 deploy/host-setup.sh       # formats it XFS on /var/lib/scylla (erases it!)
docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml up -d --build
# dashboard :8048, Grafana :3001, Prometheus :9091
```

**Which mode on a CPU-only host.** Laya is a ~400M-parameter model: on CPU it
takes roughly 50–150 ms per board, so ~10–20 decisions/s. In positions mode it
makes nearly every decision, so the run is paced by Laya on CPU and ScyllaDB
idles. Live Laya training also barely runs there, because it only steps in when
no decision is waiting. The production override therefore defaults to
`MEMORY=ntuple`: Laya makes the opening moves, then memory decides everything,
and ScyllaDB plus the Rust worker set the pace. Set `MEMORY=positions` to see
the whole-board design, at CPU-Laya speed.

To start from the fine-tuned Laya, copy its fp16 checkpoint to the host's
`models/` (mounted into the runner) and set `LAYA_MODEL=models/laya-2048-fp16`.
It's 807 MB and plays the same as the 1.6 GB fp32 one (60 games: 2,687 vs 2,666).
Skip `.venv` and `worker-rs/target` (macOS builds; the image rebuilds both).

Sizing knobs:

| | variable | i8g.4xlarge default |
|---|---|---|
| ScyllaDB shards / cores / memory | `SCYLLA_SMP`, `SCYLLA_CPUSET`, `SCYLLA_MEMORY` | 8, `0-7`, `64G` (smp must equal the cpuset size) |
| runner cores | `RUNNER_CPUSET` | `8-15` |
| Laya CPU threads | `LAYA_THREADS` | 4 (the rest go to the Rust worker) |
| games | `CONCURRENT_GAMES` | 16 |
| data directory | `SCYLLA_DATA` | `/var/lib/scylla` |

Measuring: `scripts/loadtest.py 8,16,32,64,128 60` steps concurrency and
prints throughput and p50/p99 (client and ScyllaDB) per step. To stress
ScyllaDB hardest, have every decision read it (`SEARCH_DEPTH=1
WEIGHT_TTL_MS=0`: ~80 single-row reads per decision); the default 2-ply +
cache mode is a balanced read/write mix. `scripts/record.py` +
`scripts/summarize.py` capture a whole run. For the cleanest ScyllaDB numbers,
run the runner on a second instance (`SCYLLA_HOSTS=<db private IP>`), so the
load generator doesn't share the database's CPUs. For a multi-node cluster,
list all nodes in `SCYLLA_HOSTS` and set `SCYLLA_RF=3`.

### Pushing ScyllaDB harder

In pattern mode the table is at most 262k small rows, so it sits entirely in
ScyllaDB's cache and every read is a cheap cache hit. One 8-core client runs
out before 8 shards do. To load ScyllaDB properly:
1. **Give ScyllaDB the whole database instance** and run no runner there:
   `SCYLLA_SMP=16 SCYLLA_CPUSET=0-15 SCYLLA_MEMORY=112G docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml up -d scylla prometheus grafana`
2. **Run load generators on other instances** (same repo, `deploy/docker-compose.loadgen.yml`):
   game workers only, no Laya, pointed at the database's private IP. Every
   decision reads ~80 rows (`SEARCH_DEPTH=1 WEIGHT_TTL_MS=0`), and learning
   writes counter increments.
   ```bash
   SCYLLA_HOSTS=<db private IP> TOTAL_WRITERS=<processes on all load hosts> CONCURRENT_GAMES=128 \
     docker compose -f docker-compose.yml -f deploy/docker-compose.loadgen.yml up -d --build --no-deps runner
   ```
   Add instances (and raise `TOTAL_WRITERS` to match) until ScyllaDB's reactor
   utilization or p99 moves. Each load generator has its own dashboard on
   `:8048` with its own throughput, and ScyllaDB's server-side latency.
3. **Per client:** `CONCURRENT_GAMES` (requests in flight), `RUNNER_PROCS`
   (worker processes), `SCYLLA_CONNECTIONS_PER_SHARD` (default 1; 2–4 lets
   one client keep more requests in flight per shard).

## Memory modes

`MEMORY=positions` (default) stores **whole boards**:

```sql
CREATE TABLE g2048.positions (
  board  bigint,    -- the canonical board, 4 bits per cell (engine/positions.py)
  move   tinyint,   -- 0 = up, 1 = right, 2 = down, 3 = left
  plays  counter,   -- times this move was played from this board
  score  counter,   -- points scored from this move to the end of the game, summed
  PRIMARY KEY (board, move)
);
```

Each turn reads the board's partition and plays the move with the best
recorded average outcome. When the board has never been recorded, Laya
decides. With EPSILON (5%), a recorded board lets Laya try one of its
unrecorded moves. At game end, every (board, move) played gets its outcome.

Laya keeps learning from this table while it plays (`loop/laya_live.py`,
in-process, on the same model, with the GPU used in turns: decisions first,
training steps when none are waiting, only the top 4 encoder layers + head
trained). Every recorded move becomes an example: better than the average for
its stage of the game (log2 of the tile sum) → "prefer this move here", worse →
"avoid this move here". The dashboard's *Laya learning* card shows how often
Laya picks the good moves and avoids the bad ones, on held-out boards, against
where it started.

What to expect: exact boards rarely repeat (random tile spawns), so Laya makes
most decisions and memory's hits are mostly opening boards. In a first live
run, 0.3% of decisions came from memory after 4 minutes. Early on, the
examples are mostly Laya's own moves, so the useful signal is "avoid": moves
that were followed by worse-than-usual outcomes. Laya improves only as fast as
that noisy signal allows, so play quality tracks Laya's.

`MEMORY=ntuple` stores **pattern weights** (below). Every decision is served by
memory and play is much stronger; Laya only makes the opening moves.

## What happens every turn (MEMORY=ntuple)

```
for each legal move m:   after_m, gain_m = slide(board, m)             deterministic, no random tile
2-ply:                   for every tile spawn s after m (each empty cell x {2: 90%, 4: 10%})
                         and every reply r: after_mr, gain_mr = slide(spawned board, r)
weights:                 the patterns of all those boards (~600 distinct), from a per-worker cache;
                         a miss or an entry older than WEIGHT_TTL_MS (1 s) is re-read, concurrently:
                         SELECT weight FROM ntuple WHERE tuple = ? AND pattern = ?
value:                   V(board) = sum of its 32 patterns' weights / 1000
policy:                  memory  argmax gain_m + average over s of max over r (gain_mr + V(after_mr))
                         laya    memory barely knows these boards (< 50% of patterns seen)
learn (TD(0)):           the previous afterstate's patterns get
                         α/32 · (gain_m + V(after_m) − V(previous)) · 1000   each; at game over, target 0
write:                   increments are averaged per pattern and flushed every 100 ms (also to the cache):
                         UPDATE ntuple SET weight = weight + ? WHERE tuple = ? AND pattern = ?
```

Search only decides which move to play; learning uses the plain pattern
values. `SEARCH_DEPTH=1` and `WEIGHT_TTL_MS=0` give the simpler variant, where
every decision reads its ~80 patterns straight from ScyllaDB.

```sql
CREATE TABLE g2048.ntuple (
  tuple   tinyint,   -- which cell shape: outer row, inner row, corner 2x2, center 2x2
  pattern int,       -- the exact tile exponents in those 4 cells, 4 bits each
  weight  counter,   -- round(weight * 1000)
  PRIMARY KEY ((tuple, pattern))
);
```

At most 4 × 16⁴ = 262k rows. Every read and write is a single-row partition.
The keyspace uses tablets, which requires ScyllaDB 2026.3+ for counter tables.

### The game worker is Rust

The first runner played the games in Python. One Python process tops out at a
few thousand requests per second, and each decision needs dozens of reads, so
requests queued inside the client: 6 processes managed ~450 decisions/s, with a
client read p99 of ~190 ms while ScyllaDB itself answered in ~7 ms.

`worker-rs/` is the same worker in Rust: game engine, patterns, policy, search,
TD and flushing, on [scylla-rust-driver](https://github.com/scylladb/scylla-rust-driver),
in one multi-threaded process. It speaks the same line-by-line JSON protocol
to the Python main process, which keeps Laya, the dashboard and the metrics.
`tests/parity.rs` checks it against values generated from the Python code
(`scripts/gen_rust_vectors.py`): slides, scores, pattern encodings, canonical
keys, TD increments, flush steps, latency buckets and 2-ply search values.
`run.sh` builds it when `cargo` is present, and the Docker image builds it in a
first stage. `WORKER=python` uses the Python worker (`loop/worker.py`), which
stays as the readable reference.

### Why patterns, and why TD

A pattern is what a small group of cells holds, with exact tile values: the top
row reads `2 8 64 512`, the bottom-left 2×2 reads `16 4 / 128 32`. Each of the
4 shapes is read in all 8 rotations and mirror images of the board, so a board
has 32 patterns and its value is automatically the same for all its symmetric
versions. Patterns repeat constantly across games, so memory fills quickly,
and nothing about the board is blurred.

The weights are learned with TD(0): after each move, the previous board's value
moves a little toward "points just scored + value of the new board". Every step
is an addition, so each weight is a ScyllaDB counter holding weight × 1000.
Storing integers learns as well as floats (see *Measured*).

Concurrent games read slightly stale weights (writes are flushed every 100 ms),
so many of them compute nearly the same correction for the same popular
pattern. If those corrections were **summed**, the step size would be
multiplied by the number of games sharing a pattern, and learning diverges (it
did: the first live run overflowed 64-bit counters). Each worker therefore
writes the **average** correction per pattern. It then divides that by
min(workers, how many of its own games touched the pattern this flush).
Popular patterns, which every worker is pushing, get split across all of them;
rare late-game patterns, usually touched by one worker only, keep their full
step. Finally the step counts min(touches, `LEARN_CAP`=16) times: on a fast
host each game makes many moves per flush, and a plain average collapsed
them into one step (64 games at ~24 moves per flush: 7.5k average after 3k
simulated games, vs 19.2k with a flush per move and 18.5k with the cap).
`scripts/sim_ntuple_concurrent.py` reproduces all of this. At 3,000
simulated games, with 60 games on 6 writers:

| increments per pattern | avg score | 1024 / 2048 |
|---|---|---|
| summed (no division) | 1,322 | diverged |
| averaged, ÷ number of workers | 10,627 | 38% / 1% |
| averaged, ÷ workers, α × 3 | 14,697 | 56% / 12% |
| averaged, ÷ workers, α × 6 | 3,303 | unstable |
| **averaged, ÷ min(workers, local touches) (runner)** | **17,612** | 56% / **24%** |
| averaged, ÷ workers that actually touched it (needs global knowledge) | 18,591 | 51% / 27% |

### How we got here

Each step was measured in the offline simulators before it reached the runner:

| memory | games | avg score | reached 512 / 1024 / 2048 / 4096 |
|---|---|---|---|
| none (random legal moves) | – | ≈1,100 | 0% / 0% / 0% / 0% |
| (board, move) with an exact board key, as in the original spec | 20k | 1,100 | hit rate < 10%, 0% after turn 50: nothing learned |
| (board, move), coarse key `rel1m` | 30k | 1,752 | 1% / 0% / 0% / 0% |
| afterstate, coarse key `rel1m`, mean future points | 30k | 5,046 | 51% / 6% / 0% / 0% |
| afterstate, ranked on P(reach target tile) | 30k | 3,153 | 19% / 0.9% / 0% / 0% |
| n-tuple, mean future points per pattern | 5k | 3,870 | 38% / 1.3% / 0% / 0% |
| n-tuple TD, 4 × 6-cell, integer weights | 7k | 18,980 (rising) | 14% / 56% / 27% / 0.6% |
| **n-tuple TD, 4 × 4-cell (runner)** | 12k | **23,683** | 10% / 37% / **45%** / **4.8%** |
| same, 64 concurrent games, averaged increments | 4k | 20,154 | 16% / 48% / 32% / 1.4% |
| same, 64 concurrent games, summed increments | – | diverged | weights → ∞ |

The main lessons:
- An exact board never repeats (random tile spawns), and a coarse one blurs
  too much to learn from.
- The value of the board a move *produces* is a much sharper signal than
  "how did this move go from here".
- Average points beat "chance of reaching a big tile", because a yes/no
  outcome is too noisy to learn from.
- Pattern weights only mean something added together, which is what TD
  corrects and per-pattern averages don't.
- Concurrent learning needs averaged updates.

### Looking ahead (`scripts/search_bench.py`)

The runner picks moves one ply deep. The best 2048 programs also search: they
average over the possible tile spawns and take the best reply (expectimax).
Using the same teacher weights, with no retraining:

| search | games | avg score | median | 1024 / 2048 / 4096 / 8192 | patterns per decision | time per decision (Python) |
|---|---|---|---|---|---|---|
| 1-ply (runner) | 60 | 23,664 | 24,724 | 92% / 53% / 5% / 0% | 88 | 0.05 ms |
| 2-ply expectimax | 60 | 47,637 | 50,410 | 98% / 90% / 53% / 2% | 602 | 2 ms |
| 3-ply expectimax | 20 | 58,673 | 60,204 | 100% / 95% / 75% / 0% | 2,719 | 85 ms |

For reference, published 2022 results (much larger networks, far longer
training, deeper search) reach 16384 in >95% of games. 2-ply would need ~600
pattern weights per decision, which only works in the runner with a per-worker
weight cache kept in sync with ScyllaDB.

## Measured

Live runs from an empty table on a shared laptop (Apple M-series, 12 cores;
ScyllaDB 2026.3.1 in Docker Desktop with `--smp 4`, 4 GB; Laya fine-tuned
(`models/laya-2048`) on MPS). Everything, including the load generator,
shares one machine, so treat throughput and latency as illustrative, not as a
benchmark.

**Rust worker, 12 games, 15 minutes each:**

| | 1-ply, every decision reads ScyllaDB | **2-ply + weight cache (default)** |
|---|---|---|
| games played | 3,174 | 3,734 |
| avg score, last 500 games | 7,227 | **14,923** (still rising) |
| last 1,000 games reaching 1024 / 2048 | 23% / 0.1% | **57% / 17%** |
| best score | 26,676 | 36,832 |
| decisions/s | 1.1–1.5k | ~2.7k |
| ScyllaDB reads/s / counter writes/s | 90–125k / 12k | 30–33k / 22k |
| read p99: ScyllaDB (server) / client | 6–10 / 15–18 ms | 5–7 / 12–15 ms |

The score curve for 2-ply, from empty memory: 10.3k at minute 3, 12.3k at 6,
13.5k at 9, 14.7k at 12, 14.9k at 15.

**Python vs Rust worker, 1-ply**, concurrency sweep (`scripts/loadtest.py`):
6 Python processes reached ~450 decisions/s, with client read p99 ~190 ms
while ScyllaDB's own p99 was ~7 ms: requests were queueing in the Python
client. One Rust process:

| games | decisions/s | ScyllaDB read p50 / p99 | client read p50 / p99 |
|---|---|---|---|
| 8 | 1,185 | 0.6 / 1.6 ms | 1.0 / 4.4 ms |
| 16 | 1,428 | 0.9 / 13 ms | 3.4 / 22 ms |
| 32 | 1,538 | 1.1 / 45 ms | 4.1 / 55 ms |
| 60 | 1,445 | 1.0 / 85 ms | 3.7 / 89 ms |

From ~16 games, the ScyllaDB node (4 shards at 62–78% reactor utilization,
sharing the laptop with the load generator) sets the pace, and more games only
add queueing. Hence the default of 12 games (6 of them slowed-down spotlight
games).

Earlier, with the Python worker and 1-ply (6 processes, 60 games, a step
division since fixed), the average reached 7,875 after 30 minutes.

### Laya on its own

`scripts/laya_bench.py` plays the same 60 seeded games with each decider, without memory:

| decider | avg score | median | reached 256 / 512 | move mix U / D / L / R |
|---|---|---|---|---|
| random legal move | 1,049 | 1,008 | 7% / 0% | 25 / 25 / 25 / 25 |
| greedy: most points now | 1,840 | 1,454 | 30% / 3% | 25 / 25 / 26 / 25 |
| Laya, spec prompt (raw board) | 882 | 736 | 5% / 0% | 21 / **66** / 5 / 8 |
| Laya + per-move facts in the state | 1,124 | 1,102 | 8% / 0% | **66** / 17 / 8 / 10 |
| Laya + per-move facts as the options | 1,036 | 936 | 3% / 0% | 15 / **69** / 15 / 1 |

The per-move facts are points scored, empty cells left, whether the largest tile
stays in a corner, and merges available next, all computed by the game engine.

Zero-shot, Laya (the English checkpoint; version 0.3.10 warns that its
calibration temperatures are invalid) plays at or below random. That holds even
when each option is spelled out with the facts that make a move good. Its picks
follow a strong position bias (66–69% on one option) rather than the content,
and its confidence averages 0.008–0.05. Batched, it costs ~13 ms per board with
the spec prompt and ~42–48 ms with the facts.

Out of the box, then, Laya contributes speed and batching, not judgement.

### Distilling memory into Laya

The learned memory can teach Laya. `scripts/distill.py`:
1. Takes a teacher: n-tuple weights, either from the simulator
   (`sim_ntuple.py --save`) or exported from the live `g2048.ntuple` table.
2. Records 32k boards from 594 teacher-played games (10% random moves, for
   coverage), each labelled with the teacher's move.
3. Fine-tunes Laya's PyTorch model on them, with the runner's exact spec prompt,
   and writes a checkpoint that `laya.load()` accepts.

The `laya` package has no training API, so the script trains the model
directly: cross-entropy on the teacher's move over the four option markers,
AdamW, 2 epochs, ~2 hours on an M-series Mac (MPS). Agreement with the teacher
on held-out boards went from 22% (chance) to 40.7% after epoch 1 and 45.5%
after epoch 2.

| decider (same 60 games) | avg score | median | 256 / 512 / 1024 / 2048 |
|---|---|---|---|
| random legal move | 1,049 | 1,008 | 7% / 0% / 0% / 0% |
| greedy: most points now | 1,840 | 1,454 | 30% / 3% / 0% / 0% |
| stock Laya | 882 | 736 | 5% / 0% / 0% / 0% |
| **fine-tuned Laya** | **2,666** | **2,234** | **50% / 15%** / 0% / 0% |
| teacher (n-tuple memory) | 23,664 | 24,724 | 98% / 95% / 92% / 53% |

Same prompt and same speed (~14 ms per board, batched). The position bias is
gone (move mix 19/30/24/28%). Fine-tuned Laya is still ~9× weaker than the
memory that taught it. Its job is a better first guess on boards memory
doesn't know, not to replace memory. To use it in the runner:
`LAYA_MODEL=models/laya-2048 ./run.sh`.

```bash
.venv/bin/python -m scripts.sim_ntuple --games 8000 --save models/teacher_4x4.pkl   # or: scripts.distill export
.venv/bin/python -m scripts.distill dataset --stride 10
.venv/bin/python -m scripts.distill train --epochs 2          # writes models/laya-2048 (fp16, ~800 MB)
.venv/bin/python -m scripts.laya_bench --model models/laya-2048 --variants random,greedy,teacher,laya_spec
```

### Should Laya decide where memory is uncertain? (`scripts/laya_uncertain.py`)

Memory partly trained (1,500 games, with an update count per pattern), the
runner's 2-ply search, the same 100 games per variant. A decision is uncertain
when >= 25% of the candidate boards' patterns have < 50 updates, or memory's
top two moves are within 0.2%. That's about 16–27% of decisions. Variants
differ only on those decisions:

| on uncertain boards | avg score | median | 1024 / 2048 / 4096 | picks memory's best |
|---|---|---|---|---|
| memory's best move (runner) | **26,322** | 27,218 | 95% / **61%** / **6%** | – |
| coin flip between memory's top two (control) | 15,189 | 15,080 | 92% / 13% / 0% | 50% |
| fine-tuned Laya between memory's top two | 19,076 | 16,306 | 97% / 36% / 0% | 56% |
| fine-tuned Laya, any legal move | 15,643 | 15,122 | 91% / 18% / 0% | 44% |

Fine-tuned Laya carries real signal: it beats the coin flip by ~25%. But even
on uncertain boards, memory's ranking is much better, so handing those
decisions to Laya costs ~27% of the score. In this demo Laya's roles are the
cold start and learning from memory (distillation), not overriding memory.

### High scores: train a teacher offline, warm-start ScyllaDB

`worker-rs/src/bin/train.rs` trains the same pattern memory offline on all cores
(TD(0), ~2.4M moves/s on 6 laptop cores) and evaluates it with k-ply expectimax:

| 4 × 6-cell patterns, same seeds | games | avg score | median | 8192 | 16384 |
|---|---|---|---|---|---|
| 200k training games, 1-ply | 200 | 93,206 | 80,488 | 38.5% | 0% |
| 200k training games, 3-ply | 60 | 178,020 | 173,212 | 91.7% | 18.3% |
| 1.2M training games (~35 min), 2-ply | 200 | 192,447 | 173,176 | 92.5% | 29.0% |
| **1.2M training games, 3-ply** | 60 | **231,807** | 177,420 | **100%** | **45.0%** |

Per-stage weights (separate weights once a 2048, 4096… exists) were worse at 200k games
(60k vs 89k average at 1-ply); they may pay off with much longer training.

```bash
worker-rs/target/release/train train --tuples 4x6 --games 1000000 --save-every 100000 --out models/teacher.bin
worker-rs/target/release/train eval --weights models/teacher.bin --depth 3 --games 60
worker-rs/target/release/train import --weights models/teacher.bin      # TRUNCATE + 19.7M counters, ~5 min
MEMORY=ntuple TUPLES=4x6 SEARCH_DEPTH=2 ./run.sh                         # live, warm-started, keeps learning
```

Live on the laptop after the import (2-ply, 12 games): the first 7 games averaged
210,591, three reached 16384, best score 310,488. That's ~500 decisions/s, with each
decision's patterns read through the worker's 1 s cache (~120–140k reads/s + ~10k
counter writes/s, ScyllaDB read p99 ~35–40 ms on the laptop).

### Laya the Tetris way, and as a "think harder" switch

The Laya Tetris head (huggingface.co/leehack/laya-tetris-head) describes each candidate
with engine-computed facts, trains only Laya's decision head on soft labels from a
heuristic, and clears 48 lines vs the heuristic's 56. The same recipe for 2048
(`scripts/laya_2048.py`: each move described by points, empty cells, merges,
corner, orderliness, max tile; soft labels from the n-tuple + 2-ply teacher) reached
51% agreement with the teacher's move (24% before). Playing alone it averaged
**2,051** and never reached 1024, vs the teacher's 93k at 1-ply. In Tetris the teacher
*is* a weighted sum of the facts in the text. In 2048 the teacher's strength lives in
the exact tile layout (patterns + search), which no short description carries.

As a switch deciding when to escalate from 1-ply to 3-ply search
(`scripts/laya_escalate.py`), trained Laya avoided 15.8 / 31.3 / 42.2% of the regret
at 10 / 20 / 30% escalation budgets, vs 15.2 / 36.1 / 50.3% for "fewest empty cells"
and 78 / 94.5 / 99.9% for a perfect switch. Its loss settled at the entropy of the
label balance, so it learned how often positions are risky, not which ones. A Laya call
(10–25 ms) also costs more than the 1.4 ms 3-ply search it would gate.

So in this demo Laya makes the opening moves and learns from memory. The scores come
from the pattern memory and search.

## Other changes from the original spec

| Spec | Problem | Here |
|---|---|---|
| Two independent `random()` draws | Exploration on known boards happens at ε², plus a needless Laya call | One draw per turn (`EPSILON`, 0 by default: TD learns fine greedily, because tile spawns are random) |
| Unlogged batches grouped by partition vs individual writes: "benchmark both" | Every pattern is its own single-row partition, so per-partition batches hold one row, and multi-partition batches are an anti-pattern | Increments are averaged locally per pattern and flushed as individual counter updates, bounded by `WRITE_CONCURRENCY`, never retried |
| One runner process | One Python process saturates a core long before ScyllaDB does, so client queueing would show up as "ScyllaDB p99" | `RUNNER_PROCS` game workers + one main process that owns Laya (one model, one micro-batch queue). Server-side p99 is scraped from ScyllaDB and shown next to client p99 |
| Laya state includes the running score | Answers can't be cached | Score omitted, so Laya's answer is a pure function of the board and is cached (LRU) |
| FIFO Laya queue | While Laya is the bottleneck, no game gets far | Priority by turn number with aging: the most advanced games are served first |
| `tablets = {'enabled': false}` for counters | Needed before ScyllaDB 2026.3 | Counters on tablets (ScyllaDB 2026.3.1) |

## Adapt it to your own problem

The loop doesn't know anything about 2048. Replace three things:

1. **State encoder:** `engine/ntuple.py`, which says which parts of a state
   become patterns. Pick small groups of fields whose exact joint values
   matter, and check in the simulator (`scripts/sim_ntuple.py`) that they
   repeat and learn.
2. **Option set and its result:** the legal moves and `slide()` (what each
   option leads to before randomness), and the Laya question
   (`loop/decider.py::QUESTIONS`, `laya_state`). Laya takes any JSON state and
   a `choice` question over your options.
3. **Reward:** the points a move scores (`gain`). Any number where higher is
   better works: revenue, success = 1 / failure = 0, negative latency.

`loop/policy.py` (greedy on reward + learned value, TD increments, ask the
model when memory is new) and the ScyllaDB schema don't change.

## Configuration

| env | default | |
|---|---|---|
| `SCYLLA_HOSTS` | `127.0.0.1` | comma-separated contact points |
| `SCYLLA_USER` / `SCYLLA_PASSWORD` | – | ScyllaDB Cloud credentials |
| `SCYLLA_DC` | – | local datacenter (e.g. `AWS_US_EAST_1`) |
| `SCYLLA_RF` | `1` | replication factor used when creating the keyspace |
| `SCYLLA_CL` | `LOCAL_ONE` | consistency level for reads and counter writes |
| `SCYLLA_METRICS_URL` | `http://<host>:9180/metrics` for a single local host | server-side latency source for the dashboard |
| `CONCURRENT_GAMES` | `64` (positions), `12` (ntuple, Rust), `60` (Python) | total games, split across worker processes |
| `RUNNER_PROCS` | `1` (Rust), `cpu_count/2` max 8 (Python) | game worker processes |
| `MEMORY` | `positions` | `positions` (whole boards + Laya, Laya keeps learning) or `ntuple` (pattern weights) |
| `LAYA_TRAIN` | `1` in positions mode | keep training Laya from `g2048.positions` while it plays |
| `LAYA_TRAIN_LAYERS` / `LAYA_TRAIN_LR` / `LAYA_TRAIN_BATCH` | `4` / `2e-5` / `32` | trained top encoder layers (+ head), learning rate, batch size |
| `LAYA_TRAIN_ROWS` / `LAYA_TRAIN_REFRESH_S` / `LAYA_TRAIN_MIN` | `100000` / `60` / `1000` | rows sampled per refresh, refresh interval, examples needed to start |
| `WORKER` | `rust` if built, else `python` | game worker implementation (positions needs `rust`) |
| `SEARCH_DEPTH` | `2` (Rust), `1` (Python) | 1 = greedy on pattern values, 2 = expectimax over tile spawns and replies |
| `WEIGHT_TTL_MS` | `1000` (Rust) | per-worker weight cache lifetime; `0` reads every pattern from ScyllaDB each decision |
| `TUPLES` | `4x4` | pattern set: `4x4` (4-cell shapes) or `4x6` (6-cell, stronger eventually, 20× more rows) |
| `ALPHA` | `0.1` | TD step size (divided by the 32 patterns) |
| `WEIGHT_SCALE` | `1000` | weights are stored as round(weight × scale) |
| `FLUSH_MS` | `100` | how often each worker writes its averaged increments |
| `LEARN_CAP` | `16` | an averaged pattern step counts min(touches in the flush, cap) times |
| `MIN_COVERAGE` | `0.5` | below this share of known patterns, ask Laya |
| `EPSILON` | `0.05` (positions), `0` (ntuple) | positions: chance Laya tries an unrecorded move on a known board; ntuple: random-move rate |
| `DECIDER` | `laya` | `laya` or `random` (no model) |
| `LAYA_MODEL` | `convaiinnovations/laya` | hub id or local checkpoint folder (e.g. `models/laya-2048` from `scripts/distill.py`) |
| `LAYA_DEVICE` | auto | `cuda`, `mps` or `cpu` |
| `LAYA_BATCH` / `LAYA_FLUSH_MS` | `64` / `10` | micro-batch size and max wait |
| `WRITE_CONCURRENCY` | `128` | in-flight counter updates per worker |
| `SCYLLA_CONNECTIONS_PER_SHARD` | `1` | Rust worker connections per ScyllaDB shard |
| `TOTAL_WRITERS` | `RUNNER_PROCS` | worker processes writing pattern increments across all hosts |
| `SPOTLIGHT_GAMES` / `SPOTLIGHT_DELAY_MS` | `6` / `25` | games shown on the dashboard and their per-move delay (0 = full speed); switchable live on the dashboard |
| `PORT` | `8048` | dashboard, websocket and `/metrics` |

## Layout

```
engine/      game2048.py (rules), positions.py (whole-board keys), ntuple.py (pattern features),
             canonical.py (8 symmetries)
worker-rs/   the Rust game worker (default): game, ntuple, policy, search, memory (ScyllaDB + cache), worker (IPC)
loop/        runner.py (main: web + Laya + metrics), decider.py, laya_live.py + laya_train.py (Laya learning),
             metrics.py; worker.py, policy.py,
             memory.py (the Python reference worker)
web/         index.html: live dashboard, no external dependencies
schema/      schema.cql (the runner also applies it)
dashboards/  Grafana dashboard + provisioning, prometheus.yml
scripts/     sim_ntuple.py, sim_ntuple_concurrent.py, simulate.py (earlier board-key designs),
             laya_bench.py (Laya alone vs baselines), distill.py (teach Laya from memory),
             reset.py, record.py + summarize.py + loadtest.py (run numbers)
tests/       game rules, every symmetry × move, n-tuple symmetry, TD increments, policy
```

```bash
.venv/bin/python -m pytest tests
cargo test --release --manifest-path worker-rs/Cargo.toml    # parity with the Python code
```
