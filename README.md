# 2048 Decision Loop: Laya + ScyllaDB

Thousands of bot games of 2048 each make a decision every turn. For each legal
move, the bot works out the board that move produces (the *afterstate*, before
the random tile appears) and reads what the shared ScyllaDB memory knows about
it: how often games reached it and how many points they scored afterwards. It
plays the move with the best "points now + points expected later". If memory
knows none of the options, it asks [Laya](https://pypi.org/project/laya/), a
fast non-autoregressive decision model. When a game ends, its outcome is
written back for every afterstate it went through.

At first, almost every decision goes through Laya, so the system is GPU-bound
and plays weakly. As memory fills, almost every decision becomes a handful of
single-partition ScyllaDB reads: decisions per second rise ~50×, scores climb to
~4× the random baseline, and about half the games reach 512. You watch all of
this live in the browser.

![dashboard](docs/dashboard.png)

## Run it

```bash
docker compose up -d          # ScyllaDB + runner + Prometheus + Grafana
open http://localhost:8048    # live dashboard (games, hit rate, throughput, latency)
open http://localhost:3001    # Grafana (same story, from Prometheus)
```

**Apple Silicon / NVIDIA:** Laya runs on CPU inside Docker. For the GPU (MPS
on a Mac, CUDA on Linux), run the runner on the host instead:

```bash
docker compose up -d scylla prometheus grafana
./run.sh                      # creates .venv on first run
```

**ScyllaDB Cloud:** same runner, different environment:

```bash
SCYLLA_HOSTS=node-0.aws-us-east-1.xxxx.clusters.scylla.cloud,node-1...,node-2... \
SCYLLA_USER=scylla SCYLLA_PASSWORD=... SCYLLA_DC=AWS_US_EAST_1 SCYLLA_RF=3 ./run.sh
```

**Fresh demo:** press *Reset memory* in the dashboard, or run `python -m scripts.reset`
(truncates `g2048.afterstates`, using the same environment variables).

## What happens every turn

```
for each legal move m:   after_m, gain_m = slide(board, m)          (deterministic, no spawn)
                         key_m = canonical(after_m)
concurrently:            SELECT plays, future_score FROM afterstates WHERE board = key_m   (2–4 reads)
policy:                  memory  UCB1 on gain_m + future_score/plays     ~99% of turns once warm
                         explore least-visited option (ε)
                         laya    memory knows none of the options: ask the model (micro-batched)
game over:               for every afterstate reached: plays += 1, future_score += points scored after it
```

```sql
CREATE TABLE g2048.afterstates (
  board        text PRIMARY KEY,  -- canonical afterstate key
  plays        counter,
  future_score counter            -- sum of points scored after reaching it, to game end
);
```

Every read is a single-row partition, looked up by key.

### Why afterstates

The spec's memory was keyed by (board, move): "how did pressing Down go from
this board". That has a hard ceiling. An exact board never repeats. A coarse
board blurs very different situations together, and the average outcome of
"Down from this blur" is a weak signal. That version learned to about 1.7k
points and almost never reached 512.

An afterstate is the *result* of a move, and it's deterministic, so its value
is a much sharper question: "is landing on this board good?". Different moves
from different boards that produce the same shape share one memory entry, and
the points a move scores right away come for free. Same loop, same ScyllaDB
access pattern, much stronger play (see *Measured*).

Why rank on average future *points* rather than "chance this branch reaches
2048"? It was tried (`--policy goal|blend`, with per-board "reached 256…4096"
counters): at 30k games, P(target)-first scored 3.2k and reached 512 in 19% of
games, and even a small P bonus hurt (4.5k / 44%), vs 4.9k / 51% for plain
average points. A reached/not-reached bit is a much noisier signal than points,
and points already reflect how the branch ends: big tiles come from many merges.

### Next step: n-tuple patterns (prototype, `scripts/sim_ntuple.py`)

The coarse board key is now the limit. The standard 2048 approach scores a board
as the sum of learned values of small cell patterns (4 tuples × 8 symmetries),
trained with TD(0). Every update is an addition, so the weights fit ScyllaDB
counters (value × 1000; `--int-scale 1000` learns as well as floats):

| memory | games | avg score | 1024 / 2048 / 4096 | distinct rows | lookups per turn |
|---|---|---|---|---|---|
| coarse afterstate key (runner today) | 30,000 | 4,905 | 4.6% / 0% / 0% | 24k | 2–4 |
| n-tuple, mean future points per pattern | 5,000 | 3,870 | 1.3% / 0% / 0% | 1.3M | ~99 |
| n-tuple TD, 4× 6-cell, integer weights | 7,000 | 18,980 (rising) | 56% / 27% / 0.6% | 1.9M | ~102 |
| **n-tuple TD, 4× 4-cell** | 12,000 | **23,683** (flat) | 37% / **45%** / **4.8%** | 87k | ~88 |

Averaging per pattern doesn't work: the patterns only mean something in sum,
which is exactly what TD corrects. The cost is ~25× more (tiny, single-row)
reads per decision, and ~32 counter increments per move instead of one per
board at game end. Because counter increments add, workers can sum their
deltas locally for ~100 ms and flush one increment per pattern.

## Measured

A live run from an empty table on a shared laptop (Apple M-series, 12 cores;
ScyllaDB 2025.4 in Docker Desktop with `--smp 2`, 4 GB; Laya on MPS; 6 worker
processes; 400 concurrent games). Everything, including the load generator,
shares one machine, so treat the throughput and latency as illustrative, not as
a benchmark:

| minute | decisions/s | memory hit rate | games | avg score (last 500) | Laya states/s | ScyllaDB read p99 (server) |
|---|---|---|---|---|---|---|
| 1 | 95 | 0% | 0 | – | 95 | 1.3 ms |
| 3 | 72 | 10% | 5 | 187 | 63 | 1.3 ms |
| 4 | 117 | 48% | 24 | 333 | 57 | 1.5 ms |
| 5 | 3,681 | 98.7% | 548 | 2,575 | 44 | 1.5 ms |
| 7 | 5,917 | 99.8% | 2,744 | 4,129 | 12 | 8 ms |
| 10 | 5,581 | 99.9% | 5,362 | 4,645 | 4 | 14 ms |

At minute 10, over the last 1,000 games: 256: 39%, **512: 46%, 1024: 3.5%**;
best score 14,456. Each decision reads 2–4 afterstate partitions (~18k
reads/s + ~5k counter writes/s at the end). Throughput is capped by the Python
client and by this laptop's CPU, which is shared with the ScyllaDB VM. Server
p99 was ~1–1.5 ms until the load generator saturated the machine.

Offline, the same policy against an in-memory dict (`python -m scripts.simulate`),
average score and max-tile distribution over the last 5,000 games:

| memory | key | games | avg score | max tile 256 / 512 / 1024 |
|---|---|---|---|---|
| none (random legal moves) | – | – | ≈1,100 | 8% / 0% / 0% |
| (board, move), as in the spec | `exact` | 20k | 1,100 | hit rate < 10%, 0% after turn 50 |
| (board, move), fixed policy | `rel1m` | 30k | 1,752 | 34% / 1% / 0% |
| afterstate | `exact` | 30k | 1,108 | 8% / 0% / 0% |
| afterstate, TD(0) credit | `rel2m` | 15k | 3,687 | 56% / 30% / 0% |
| afterstate | `rel2m` | 20k | 3,524 | 45% / 30% / 1% |
| **afterstate (default)** | **`rel1m`** | **30k** | **5,046** | **34% / 51% / 6%** |

The default was still improving at 30k games.

Laya itself (English checkpoint, `predict_batch`): ~27 ms for one state and
~9–10 ms per state in batches of 32–128 on MPS, so **~60–100 decisions/s**
(later-game boards are longer inputs). Its zero-shot 2048 play is close to
uniform: calibrated confidence is about 0.002–0.03, and it prefers "down" 85%
of the time on random boards. As intended, the learning comes from the memory,
not the model. Laya's job is to make a reasonable first move on situations
nobody has seen, fast, and in batches.

## How this differs from the original spec, and why

A review of the spec found problems that would have broken the demo. All of
them are fixed here:

| Spec | Problem | Here |
|---|---|---|
| Memory keyed by (board, move), exact 16-hex-char board key | Exact boards stop repeating after ~turn 50 (random tile spawns): the hit rate plateaus below 10% and nothing is learned. Coarse board keys fix reuse, but "move M from this blurred board" is a weak signal: ~1.7k points, 512 in ~1% of games | Memory keyed by **afterstate** (the board a move produces) with the coarse `rel1m` key: each cell is *empty / max tile / other*, plus which moves would merge. The move is chosen on points now + the afterstate's average future points |
| Memory path = argmax of mean final score once total plays ≥ 5 | Laya is deterministic, so the first 5 plays are all Laya's move and argmax replays it forever. Memory learns nothing Laya didn't already say | UCB1 over the legal moves' afterstates. Unseen ones get the largest exploration bonus, so alternatives are tried and the winner comes from outcomes. Laya is asked only when memory knows *none* of the options |
| Two independent `random()` draws | Exploration on known boards happens at ε², plus a needless Laya call | One draw per turn |
| Credit = final game score | Every move is credited with points scored before it, which is high variance | `future_score` = points scored after reaching the afterstate, to game end (return-to-go). TD(0) bootstrapping was also tried; Monte Carlo was better here |
| Unlogged batches grouped by partition vs individual writes: "benchmark both" | Every afterstate is its own single-row partition, so per-partition batches hold one row, and multi-partition batches are an anti-pattern | Concurrent individual counter updates, bounded by `WRITE_CONCURRENCY`, never retried |
| One runner process | Python saturates one core at ~4–6k decisions/s, so client queueing would show up as "ScyllaDB p99" | `RUNNER_PROCS` game workers + one main process that owns Laya (one model, one micro-batch queue). Server-side p99 is scraped from ScyllaDB and shown next to client p99 |
| Laya state includes the running score | Answers can't be cached | Score omitted, so Laya's answer is a pure function of the board and is cached (LRU) |
| FIFO Laya queue | With an empty memory and 400 games at ~100 decisions/s, no game finishes for ~10 minutes, so nothing is written | Priority by turn number: the most advanced games finish first and start filling memory within ~2 minutes |
| `MIN_PLAYS=5` before trusting memory | Laya (~60–100 states/s here) is the warm-up bottleneck, and every play below the threshold is a Laya call | Gone: memory is trusted as soon as it knows any option, and UCB handles the rest |

Also: ScyllaDB versions that can't put counter tables on tablets need
`tablets = {'enabled': false}`. The runner creates the schema itself (with
`SCYLLA_RF`) and adds that clause when it's supported.

## Adapt it to your own problem

The loop doesn't know anything about 2048. Replace three things:

1. **State encoder / canonicalizer:** `engine/canonical.py::canonical(board) -> (key, sym)`,
   applied to the *afterstate* (`slide(board, move)`). The key decides what
   counts as "the same situation". Too exact and nothing repeats; too coarse and
   different situations blur together. Measure hit rate and outcome with
   `scripts/simulate.py` before investing anywhere else. If your options don't
   have a deterministic result to key on, key on (state, option) instead:
   `--policy action` in the simulator is that variant.
2. **Option set:** the legal moves (`Game.legal_moves`) and the Laya question
   (`loop/decider.py::QUESTIONS`, `laya_state`). Laya takes any JSON state and
   a `choice` question over your options.
3. **Outcome signal:** the value written at the end of an episode
   (`Memory.record_game`, here `final_score - score_before_move`). Any number
   where higher is better works: revenue, success = 1 / failure = 0, negative latency.

`loop/policy.py` (UCB1 + ε + ask the model when nothing is known) and the
ScyllaDB schema don't change.

## Configuration

| env | default | |
|---|---|---|
| `SCYLLA_HOSTS` | `127.0.0.1` | comma-separated contact points |
| `SCYLLA_USER` / `SCYLLA_PASSWORD` | – | ScyllaDB Cloud credentials |
| `SCYLLA_DC` | – | local datacenter (e.g. `AWS_US_EAST_1`) |
| `SCYLLA_RF` | `1` | replication factor used when creating the keyspace |
| `SCYLLA_CL` | `LOCAL_ONE` | consistency level for reads and counter writes |
| `SCYLLA_METRICS_URL` | `http://<host>:9180/metrics` for a single local host | server-side latency source for the dashboard |
| `CONCURRENT_GAMES` | `400` | total games, split across worker processes |
| `RUNNER_PROCS` | `cpu_count/2`, max 8 | game worker processes |
| `KEY_MODE` | `rel1m` | `exact`, `rel<N>`, optionally with an `m` suffix |
| `EPSILON` | `0.05` | exploration rate on known boards |
| `UCB_C` | `0.1` | UCB exploration constant (values normalized per turn) |
| `DECIDER` | `laya` | `laya` or `random` (no model; also a baseline) |
| `LAYA_DEVICE` | auto | `cuda`, `mps` or `cpu` |
| `LAYA_BATCH` / `LAYA_FLUSH_MS` | `64` / `10` | micro-batch size and max wait |
| `WRITE_CONCURRENCY` | `128` | in-flight counter updates per worker |
| `SPOTLIGHT_GAMES` / `SPOTLIGHT_DELAY_MS` | `6` / `150` | games shown on the dashboard, slowed down to be watchable |
| `PORT` | `8048` | dashboard, websocket and `/metrics` |

## Layout

```
engine/      game2048.py (rules, precomputed line table), canonical.py (8 symmetries, key modes, move mapping)
loop/        policy.py, memory.py, decider.py, metrics.py, worker.py (game processes), runner.py (main: web + Laya)
web/         index.html: live dashboard, no external dependencies
schema/      schema.cql (the runner also applies it)
dashboards/  Grafana dashboard + provisioning, prometheus.yml
scripts/     simulate.py (offline policy/key experiments), reset.py, record.py + summarize.py + loadtest.py (run numbers)
tests/       game rules, every symmetry × move, policy
```

```bash
.venv/bin/python -m pytest tests
```
