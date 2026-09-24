# 2048 Decision Loop: Laya + ScyllaDB

Many bot games of 2048 each make a decision every turn, and all of them share
one memory in ScyllaDB. For each legal move, the bot works out the board that
move produces (the *afterstate*, before the random tile appears) and scores it
with an **n-tuple network**: the sum of learned weights of the small cell
patterns on that board, about 32 of them, each one a single-row read from
ScyllaDB. It plays the move with the best "points now + learned value". After
every move, the previous board's patterns get a counter increment that moves
their value toward what actually followed (TD learning). While memory is still
empty, [Laya](https://pypi.org/project/laya/), a fast non-autoregressive
decision model, makes the first moves.

Every game learns from every other game, live. From an empty table, the bots
go from random-level play to building 1024s within half an hour (2048 in ~45%
of games after ~12k games, in simulation). You watch it happen in the browser:
live boards, scores, max tiles, and ScyllaDB reads, writes and latency.

![dashboard](docs/dashboard.png)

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

**Fresh demo:** press *Reset memory* in the dashboard, or run `.venv/bin/python -m scripts.reset`
(truncates `g2048.ntuple`, using the same environment variables).

## What happens every turn

```
for each legal move m:   after_m, gain_m = slide(board, m)           deterministic, no random tile
                         patterns_m = 32 (tuple, pattern) features of after_m
read (concurrently):     SELECT weight FROM ntuple WHERE tuple = ? AND pattern = ?
                         for every distinct pattern of the 2–4 candidates   (~80 single-row reads)
value:                   V(after_m) = sum of its patterns' weights / 1000
policy:                  memory  argmax gain_m + V(after_m)
                         laya    memory barely knows these boards (< 50% of patterns seen)
learn (TD(0)):           the previous afterstate's patterns get
                         α/32 · (gain_m + V(after_m) − V(previous)) · 1000   each; at game over, target 0
write:                   increments are averaged per pattern locally and flushed every 100 ms:
                         UPDATE ntuple SET weight = weight + ? WHERE tuple = ? AND pattern = ?
```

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
step. `scripts/sim_ntuple_concurrent.py` reproduces all of this. At 3,000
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

A live run from an empty table on a shared laptop (Apple M-series, 12 cores;
ScyllaDB 2026.3.1 in Docker Desktop with `--smp 2`, 4 GB; Laya on MPS; 6 worker
processes; 60 concurrent games). Everything, including the load generator,
shares one machine, so treat throughput and latency as illustrative, not as a
benchmark:

| minute | games | avg score (last 500) | decisions/s | reads/s | counter writes/s | ScyllaDB read p99 (server) |
|---|---|---|---|---|---|---|
| 5 | 332 | 4,827 | 450 | 36k | 5.8k | 6 ms |
| 10 | 668 | 5,517 | 491 | 38k | 6.3k | 10 ms |
| 15 | 947 | 6,166 | 464 | 38k | 6.1k | 6 ms |
| 20 | 1,214 | 7,046 | 468 | 39k | 6.2k | 20 ms |
| 30 | 1,707 | **7,875** (still rising) | 423 | 36k | 5.6k | 16 ms |

Over the last 1,000 games at minute 30: 512: 62%, **1024: 14%**; best score
17,076. That's already ~1.6× the best board-key design after 30k games, from
1.7k games. No 2048 yet at 30 minutes. The table held 37k pattern rows, with
no dropped writes. Each decision is ~80 single-row reads, and the Python client
(~450 decisions/s) is the bottleneck, not ScyllaDB.

This run divided every step by the number of workers. That starved the rare
late-game patterns and learned more slowly per game than the single-process
simulator (7.9k vs ~13k average around 1.7k games). The simulator reproduces
it (8.2k at 1.5k games). The runner now divides by min(workers, local touches)
instead, which simulated ~65% higher at 3k games (see *Why patterns, and why
TD*). It hasn't been re-measured live yet.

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
.venv/bin/python -m scripts.distill train --epochs 2          # writes models/laya-2048 (1.6 GB)
.venv/bin/python -m scripts.laya_bench --model models/laya-2048 --variants random,greedy,teacher,laya_spec
```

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
| `CONCURRENT_GAMES` | `60` | total games, split across worker processes (each decision issues ~80 reads) |
| `RUNNER_PROCS` | `cpu_count/2`, max 8 | game worker processes |
| `TUPLES` | `4x4` | pattern set: `4x4` (4-cell shapes) or `4x6` (6-cell, stronger eventually, 20× more rows) |
| `ALPHA` | `0.1` | TD step size (divided by the 32 patterns) |
| `WEIGHT_SCALE` | `1000` | weights are stored as round(weight × scale) |
| `FLUSH_MS` | `100` | how often each worker writes its averaged increments |
| `MIN_COVERAGE` | `0.5` | below this share of known patterns, ask Laya |
| `EPSILON` | `0` | random-move rate |
| `DECIDER` | `laya` | `laya` or `random` (no model) |
| `LAYA_MODEL` | `convaiinnovations/laya` | hub id or local checkpoint folder (e.g. `models/laya-2048` from `scripts/distill.py`) |
| `LAYA_DEVICE` | auto | `cuda`, `mps` or `cpu` |
| `LAYA_BATCH` / `LAYA_FLUSH_MS` | `64` / `10` | micro-batch size and max wait |
| `WRITE_CONCURRENCY` | `128` | in-flight counter updates per worker |
| `SPOTLIGHT_GAMES` / `SPOTLIGHT_DELAY_MS` | `6` / `150` | games shown on the dashboard, slowed down to be watchable |
| `PORT` | `8048` | dashboard, websocket and `/metrics` |

## Layout

```
engine/      game2048.py (rules), ntuple.py (pattern features), canonical.py (8 symmetries; Laya's cache key)
loop/        policy.py, memory.py, decider.py, metrics.py, worker.py (game processes), runner.py (main: web + Laya)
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
```
