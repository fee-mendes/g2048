# The 65536 player on ScyllaDB

The player from [65k.md](65k.md) (4.70% of games reach 65536, against macroxue's 3.5%) owes
its strength to stored knowledge and to search: macroxue's solved lookup tables (16 GB),
our semi-free L11 endgame table (214.6 billion solved positions, 1.6 TB), and macroxue's
depth-7 expectimax search. Here the stored knowledge, plus an n-tuple network that
replaces the search in the early game, lives in ScyllaDB. The players hold no tables;
the only work they still do on their own CPU is the search between 16384 and the endgame.

## The mixed player

Each move, first match wins (`worker-rs/src/bin/arena.rs`):

| phase | decided by | served by |
|---|---|---|
| until the first 16384 (~1/3 of all moves) | n-tuple network, 2-ply expectimax | ScyllaDB: ~950 weights per move, one concurrent batch |
| board in the L11 table's corner layout (32768..4096 + 2048) | exact L11 table | ScyllaDB: ≤4 block reads per move |
| after L11, until 65536 (the merge cascade) | macroxue search, depth 3 | CPU (small) |
| board in one of macroxue's formations | macroxue's lookup tables | ScyllaDB: ≤8 entries per move, one batch; a missing entry falls to the search |
| large tiles in a tabled chain shape | chain table (exact), near-ties split by a depth-3 search | ScyllaDB: ≤4 block reads per move |
| everything else | macroxue search, depth 7 | **CPU, ~3.4 ms per move** |

The player keeps nothing between moves (no chunk or weight cache) and never computes a
table entry: what isn't stored is left to the search. After 65536 the game plays on with
macroxue's search and tables until the board is full.

Measured over 1,000 games (seeds 6001–7000, `xue --network`, same play as the arena):

| | mixed player | all-search player (2,000 games) |
|---|---|---|
| reaches 16384 | 85.8% (network) | >95% (macroxue, published) |
| reaches L11 | 27.8% ± 2.8 | 32.2% ± 2.0 |
| finishes from L11 | 14.0% (39 of 278) | 14.6% |
| **reaches 65536** | **3.9% ± 1.2** | **4.70% ± 0.93** |
| moves not searched | 33.6% network + table moves | table moves only |
| CPU per game | ~49 s (>99% of it the depth-7 search) | ~100 s |

The network's boards convert as well as the search's once a game reaches 16384 (14.0% vs
14.6% from L11). The whole cost is the network's lower 16384 rate: 87.5% against the
search's ~97% is the 0.83× in the 65536 rate.

## Chain tables

After 16384, a strong game builds each big tile as a chain: the large tiles sit in a corner
and the next small tile is built as a twin of the smallest one, then everything merges up.
A *chain table* is an exact table for one step of that: the large tiles (every distinct
tile from the smallest one of 64 or more upwards) anchored on a shape of cells, and the
target a twin of the smallest. The solver only needs the shape and the target, not the
tile values, so one table serves every chain of that shape (`endgame::ChainTable`, built
with `endgame` table mode, placeholder big tiles, `--mode fixed --target T`).

Classifying 1.86 M of the search's decisions after 16384 this way, a handful of shapes
(2×2 corner, L of three, row of three, their 4–6-tile extensions) with targets 64–1024
cover most of them; the top 25 (shape, target) pairs cover 87%.

Built (16 cores; positions, time, disk):

| shape → target | positions | time |
|---|---|---|
| 6 tiles → 64; 5 tiles → 64, 128; 3+1 → 64, 128 | 7 M – 846 M | 1–98 s each |
| 2×2 corner → 64, 128, 256, 512 | 0.1 – 22.2 bn | 14 s – 44 min |
| L of three → 64, 128; row of three → 64, 128 | 0.3 – 5.0 bn | 47 s – 11 min |
| 2×2 corner → 1024 | 67.1 bn | 2 h 26 min |
| L of three → 512 | 155.1 bn | 6 h 24 min |

About 250 bn positions in all (~2.3 TB of files, ~1.4 TB in ScyllaDB); loading took 13.5
min for the first 13 and 37 min + 2 h 13 min for the last two; every table verified
against its files with 0 mismatches.

A table's move is exact for "make the twin with the large tiles anchored", but for small
targets almost every move succeeds with probability ~1, so the table alone picks blindly.
Moves within 0.001 of the best are therefore split by macroxue's search at depth 3 (root
scores of one shallow search). Measured from the same 1,200 unseen 16384 boards and seeds
(`xue --chain DIR... --chain-tie D`), playing to L11:

| player after 16384 | reached 32768 | reached L11 | moves by chain tables | client CPU per move |
|---|---|---|---|---|
| depth-7 search | 78.1% | 31.8% | 0% | 3.35 ms |
| 12 tables, table's first best move (400 games) | 62.2% | 15.0% | 25.0% | — |
| 12 tables, only when best < 99% (400 games) | 76.8% | 29.8% | 0.4% | — |
| 12 tables, ties by depth-2 search | 75.2% | 27.9% | 17.5% | 1.78 ms |
| 6 tables (targets ≥ 128), ties by depth 2 | 77.2% | 28.9% | 8.3% | 2.57 ms |
| 12 tables, ties by depth 3 | 76.3% | 30.0% | 16.7% | 1.77 ms |
| 13 tables (+ 2×2 → 512), ties by depth 3 | 78.3% | 30.1% | 18.7% | 1.57 ms |
| **15 tables (+ 2×2 → 1024, L → 512), ties by depth 3** | **76.2%** | **30.1%** | **22.0%** | **1.31 ms (−61%)** |

With depth-3 tie-breaks the L11 rate is within one standard error of pure search (±1.9
points), at 61% less client CPU in this phase. In the arena, after 16384, about 29% of
moves come from chain tables, 44% from macroxue's lookup tables and 27% from the search.

**How big tables really get** (an earlier estimate here was wrong): tables that anchor few
tiles and build a large tile (e.g. a 16384 with only one tile anchored, 15 free cells) are
astronomically large; sizing runs measured ×4.5 per extra free cell and ×3.6–5.5 per
doubling of the target. But strong play never needs them: it builds big tiles through
chains, where the step at hand is always a small target with many tiles anchored, which
is what 2048EndgameTablebase's tables cover too (their largest standard tables are
0.2–3.5 TB; the 24-day `free12-4096` lets four big tiles move freely).

## Why a database

On one host with the files on local disk, memory-mapping them is simplest, and ScyllaDB
cannot make the player stronger. The case for a database is everything around that host:

- **The knowledge doesn't fit a player.** 1.6 TB of endgame, 16 GB of lookup tables and
  32 million network weights can't be copied to every game worker. One cluster serves all.
- **Players become stateless.** A player starts in a fraction of a second, with no files.
- **Reads are on the critical path.** A game is ~30,000 decisions in a row, and every
  network, table or lookup decision waits on its reads, so read latency sets the pace.
  At object-store latency (~50 ms) a game would take hours.
- **Knowledge replaces compute, where it exists.** A table move costs a few reads and
  essentially no CPU; the search it replaces costs ~4.6 ms. At 1M players making 10
  moves/s, searching every move would need ~40,000 cores, while the reads (~4 M/s for
  the tables, more for the network) are what a modest ScyllaDB cluster does. What limits
  scale is the phase no stored knowledge covers yet.

## Layout

Keyspace `g2048_endgame` (created by the loader, `src/endgame_db.rs`):

| table | key | rows |
|---|---|---|
| `tables` | layout | one per endgame table: its `table` file, layer base and sizes, packing, `complete` |
| `parts` | (layout), layer, part | fences: first key of every partition (~100k for L11) |
| `blocks` | (layout, layer, part), first DESC | 1,024 consecutive positions: 6-byte keys + u16 values, as in the files (~8 KB) |
| `tuple_files` | file | macroxue table files, `complete` |
| `tuple_chunks` | (file, chunk) | 512 entries (1 KB), as in the files |
| `ntuple_nets` | name | networks: tuple set (and stages), weight count, `complete` |
| `ntuple_weights` | (net, tuple, pattern) | one weight per row (32.3 M for `early`) |

One row per endgame position would be 214.6 billion rows. Blocks cut that to 210 million
rows while keeping each lookup a single read: the partition comes from the fence list
(read once at startup), the row from `first <= key ORDER BY first DESC LIMIT 1`, and the
position from a binary search in the 8 KB block. A table, file or network is used only
once its `complete` flag is set, which the loader writes last.

## Loading and checking

```
SCYLLA_HOSTS=<host ip> endgame-load --tuples /path/tuple_moves.10a
SCYLLA_HOSTS=<host ip> endgame-load --tuples /path/tuple_moves.11b
SCYLLA_HOSTS=<host ip> endgame-load /path/l11semi                 # --from-layer K resumes
SCYLLA_HOSTS=<host ip> endgame-load /path/l11semi --verify 100000
SCYLLA_HOSTS=<host ip> endgame-load --ntuple early /path/w6.bin   # a `train` network
SCYLLA_HOSTS=<host ip> endgame-load --ntuple-check early 4        # play 4 games from ScyllaDB
```

Measured on one i8g-class host (16 Graviton4 cores): ScyllaDB 2026.3.1 in production
mode on 12 cores / 64 GB, data on the local NVMe, the loader on the other 4 cores:

| | rows | time | rate |
|---|---|---|---|
| macroxue `tuple_moves.10a` + `.11b` (16 GB) | 16.7 M | 83 s | ~200 MB/s |
| L11 semi-free table (1.6 TB, 214.6 G positions) | 210 M | **5,908 s (1 h 38 min)** | 36.3 M positions/s, ~270 MB/s |
| n-tuple network `early` (4×6 patterns) | 32.3 M | 134 s | ~240,000 rows/s |

No write failed or was retried. On disk the table takes 1.3 TB (LZ4, incremental
compaction). `--verify 100000` compared 100,000 random stored positions and 100,000
neighbouring positions (27,867 of them in the table) against the files: 0 mismatches.
Played from the same boards and seeds, games are move-for-move identical with the
tables read from files or from ScyllaDB (8 L11 games, 16,870 table reads, mean 412 µs),
and with the network read from memory or from ScyllaDB (4 games, same scores).

## The early-game network

`train` (TD(0) on afterstates, 4 patterns of 6 cells in all 8 symmetries, one weight set)
trained 16 M games in about 3 h on 16 cores: 4 M at learning rate 0.1, then 2 M-game
chunks at 0.1, 0.05, 0.05, 0.02, 0.02, 0.01. Rate of reaching each tile from an empty board:

| lookahead | 2048 | 4096 | 8192 | 16384 | 32768 | CPU per move | ScyllaDB reads per move |
|---|---|---|---|---|---|---|---|
| none (1-ply), 4 M games | 97.4% | 94.0% | 79.0% | 26.8% | 0% | ~1 µs | ~128 |
| 2-ply, 4 M games | 99.6% | 99.6% | 98.4% | 74.8% | 0% | ~30 µs | ~950 |
| 3-ply, 4 M games | 100% | 99.5% | 99.0% | 91.0% | 0.5% | ~0.8 ms | ~50,000 (not servable) |
| **2-ply, 16 M games (used)** | **99.9%** | **99.8%** | **98.7%** | **87.5%** | 0.1% | ~30 µs | ~950 |

Lowering the learning rate did most of the work after 4 M games (74.8% → 87.5%). A 2-ply
decision reads ~950 distinct weights (the 450 or so leaf boards share most of their
patterns), in one concurrent batch; 4 games on 4 cores played ~480 network moves/s with
~447,000 ScyllaDB reads/s, server p99 1.0 ms, client p99 8.5 ms.

## What did not work

- **Reading macroxue's tables through with no cache, computing missing entries.** A
  missing entry is computed by a recursion that reads the table as working memory,
  sometimes millions of times per decision: 65,000 reads/s and no moves. Fixed by never
  computing on the player (a miss goes to the search; 1.7% of lookups miss).
- **Storing search results by exact board**, so no player searches a board twice: 0.2%
  of searches hit, falling as games leave the opening. Random spawns make almost every
  board new; the store only added a read and a write per move. Removed.
- **No lookahead (1-ply)**, the only network cheap enough in reads: it loses 6% of games
  before 4096 and 21% before 8192, where the search never loses.
- **Per-stage weights** (separate weights for largest tile <2048, 2048, 4096, 8192+): 76.0%
  at 10 M games against 82.2% for one weight set; each stage sees too little data at this
  training length. Stopped.
- **A late-phase network** (trained from the network's own 16384 boards, 2 M games, from
  the early network's weights) to replace the depth-7 search from 16384 to L11: in
  training it never reached 32768 from a 16384 board (0 of 2 M games; 2-ply on 1,049
  held-out boards: 0 of 2,098, against 1 of 1,049 for the untrained early network), where
  depth 5 converts 75.5%. This phase is where the search earns the
  65536 rate; a network of this kind doesn't replace it there (chain tables, above, partly do).
- **Imitating the search with a policy network** (one move logit per pattern, trained on
  1.9 M recorded search decisions as players would online): held-out agreement rose from 44%
  to 71%, and confidence became meaningful, but handing it the moves it was ≥88% sure of
  (7.4%) cut games reaching L11 from 31.8% to 22.2%; at ≥99% it took 0.85% of moves with no
  loss, a share that grows ~0.8 points per doubling of data.
- **Learning endgame values from play** (below): it improves a good player but plateaus,
  and from nothing it learns nothing.

## Running it

```
SCYLLA_HOSTS=<host ip> arena                   # live dashboard on :8048 (web/arena.html)
SCYLLA_HOSTS=<host ip> xue -d7 --depth-after 11,3 --tables-scylla --endgame-scylla ...
```

`arena` environment: GAMES (concurrent games), NETWORK (`early`; empty = no network),
NETWORK_UNTIL (14 = hand over at 16384), DEPTH (7), DEPTH_AFTER (11,3), SPOTLIGHT_GAMES,
PORT. It streams spotlight boards (every move), moves per second by source (network,
search, lookup table, L11 table, cascade), ScyllaDB reads per second by kind, read latency
(client and ScyllaDB's own), and how far games get. There is no reset button: the
knowledge is static. Keep port 8048 behind a security group or SSH tunnel.

`xue --tables-scylla` (the offline player) caches macroxue's chunks and computes missing
entries like the original; the arena does neither.

Operational notes:

- With host networking (`deploy/docker-compose.prod.yml`) ScyllaDB listens on the host's
  address, not 127.0.0.1, so clients need `SCYLLA_HOSTS=<host ip>`.
- ScyllaDB can't reopen tablet tables with fewer shards ("reducing shard count with
  tablet-enabled tables is not yet supported"). The data was loaded with `--smp 12`, so
  this node keeps 12 shards and the players get the other 4 cores. Load with the shard
  count you intend to serve with, or share cores in overprovisioned mode.
- Pause ScyllaDB inside its container with `supervisorctl stop scylla` (and `start`).

## Can the player keep improving from play?

The n-tuple demo stopped improving around 16k because all it learns has to fit a fixed
set of weights. The alternative is a store of per-position values, improved from play
by real-time dynamic programming (RTDP, Barto, Bradtke & Singh 1995): each move backs up
the position it reached (the expectation over spawns of the best reply, using stored
values), so values improve wherever games go, with no capacity ceiling. `rtdp`
(`worker-rs/src/bin/rtdp.rs`) tests this inside the L11 table's exact rules, where the
optimum is known, starting from plausible L11 boards (exact optimum 12.3%). Threads share
one store, as players would share ScyllaDB.

| player | wins | games |
|---|---|---|
| exact table (checks the simulator: predicted 12.3%) | 12.5% | 320 |
| learning from nothing (unseen positions optimistic, the textbook setting) | **0%** | 17.6 M |
| simple heuristic prior (empty cells, pairs) + one-move lookahead, no learning | 0% | 20,000 |
| exact values with 1% noise per position, no learning | 5.3% | 2,000 |
| … + learning from play | **8.0%** (after 3,000 games) | 11,000 |
| exact values with 1% noise + one-move lookahead, no learning | 6.7% | 3,000 |
| … + learning from play | **8.8%** (after 3,000 games) | 7,000 |

Findings:

1. **Good play revisits positions.** Under optimal play, 64% of the positions a new game
   passes through were already visited by an earlier game after 3,000 games, 71% after
   5,000 (77–81% when tiles of 256 and up count as one symbol). A shared per-position
   store gets used. What would make it useless is poor play, which scatters across the
   214.6 billion positions.
2. **Learning from nothing does not work.** With no prior, every unseen position looks
   equally good, the player explores, and games end within ~8 moves. 17.6 million games
   stored 146 million positions and won none.
3. **The endgame needs precise values.** Games last ~600 moves, so small errors compound:
   1% noise on the exact values halves the win rate, 20% noise wins nothing. This is why
   heuristic players do poorly here and exact tables win.
4. **Learning from play does improve a good player.** From the 1%-noise player, backing up
   visited positions lifts the win rate from 5.3% to 8.0% within ~3,000 games (40% of the
   gap to optimal), then it plateaus: a stored value is only as good as the values of the
   unvisited positions next to it, which still hold the prior. Deeper lookahead helps a
   little (8.8%) but doesn't remove the plateau.
