//! Learning an endgame from play (real-time dynamic programming, Barto, Bradtke & Singh 1995)
//! in the MDP of a solved table, so the exact optimum is known to compare against.
//!
//! Each trial plays one game from a fresh start: greedy on the learned afterstate values
//! (unseen = --init), backing up every visited afterstate (expectation over spawns of the
//! best reply) and again in reverse at the end. Every thread shares one value store, as
//! game workers would share ScyllaDB. Prints the learning curve: success rate per window
//! of trials against the exact optimum of the same start distribution.
//!
//!   rtdp --table /home/ubuntu/tables/l11semi --max-sum 66560 --trials 2000000 --threads 12

use g2048_worker::endgame::{best_probe, tile_sum, transform, MulHasher, Table};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::Instant;

static MOVES: AtomicU64 = AtomicU64::new(0);

type Map = HashMap<u64, f32, BuildHasherDefault<MulHasher>>;

/// Learned afterstate values, sharded to keep threads apart.
struct Store {
    shards: Vec<RwLock<Map>>,
}

impl Store {
    fn new() -> Self {
        Store { shards: (0..1024).map(|_| RwLock::new(Map::default())).collect() }
    }
    fn shard(&self, a: u64) -> &RwLock<Map> {
        let h = (a ^ (a >> 29)).wrapping_mul(0xbf58476d1ce4e5b9);
        &self.shards[(h >> 54) as usize]
    }
    fn get(&self, a: u64) -> Option<f32> {
        self.shard(a).read().unwrap().get(&a).copied()
    }
    fn set(&self, a: u64, v: f32) {
        self.shard(a).write().unwrap().insert(a, v);
    }
    fn len(&self) -> usize {
        self.shards.iter().map(|s| s.read().unwrap().len()).sum()
    }
}

struct Learner<'a> {
    table: &'a Table,
    store: &'a Store,
    max_sum: u32,
    init: f32,
    /// Unseen afterstates get a heuristic prior (empty cells, mergeable pairs) scaled by
    /// `init` instead of the constant `init`.
    heuristic: bool,
    /// Choose moves by a fresh one-step backup of each candidate instead of its stored value.
    lookahead: bool,
    /// Play without storing anything (the prior policy's own success rate).
    learn: bool,
    /// Values from the solved table instead (the optimal policy; checks the simulator).
    oracle: bool,
    /// Recurrence: per key kind, the afterstates seen by earlier trials (--recur).
    seen: Option<Vec<Store>>,
    /// Prior for unseen afterstates: the exact value times a fixed per-state lognormal
    /// factor exp(sigma * z) (a good but imperfect player). 0 = off.
    noisy: f32,
    /// Exact values read so far (the table is on disk).
    memo: Store,
}

/// A fixed standard-normal-ish number per afterstate (sum of 4 uniforms from a hash).
fn z(a: u64) -> f32 {
    let mut h = a.wrapping_mul(0x9e3779b97f4a7c15);
    let mut s = 0f32;
    for _ in 0..4 {
        h ^= h >> 31;
        h = h.wrapping_mul(0xbf58476d1ce4e5b9);
        s += (h >> 40) as f32 / (1u64 << 24) as f32;
    }
    (s - 2.0) * 3f32.sqrt()
}

/// Keys for recurrence: the exact afterstate, then with free-cell ranks >= 8 (256+) and
/// >= 6 (64+) merged into one symbol, like large-tile masking.
const RECUR_KINDS: usize = 3;
fn recur_key(kind: usize, a: u64, layout: u64) -> u64 {
    let cap = [16u64, 8, 6][kind];
    (0..16).fold(0u64, |k, i| {
        let r = (a >> (4 * i)) & 15;
        let fixed = (layout >> (4 * i)) & 15 != 0;
        k | (if fixed { r } else { r.min(cap) }) << (4 * i)
    })
}

static RECUR: [[AtomicU64; 2]; RECUR_KINDS] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; RECUR_KINDS];

/// Empty cells plus half the adjacent equal pairs, over 16.
fn prior(a: u64) -> f32 {
    let mut score = 0f32;
    for i in 0..16 {
        let r = (a >> (4 * i)) & 15;
        if r == 0 {
            score += 1.0;
            continue;
        }
        if i % 4 < 3 && (a >> (4 * (i + 1))) & 15 == r {
            score += 0.5;
        }
        if i < 12 && (a >> (4 * (i + 4))) & 15 == r {
            score += 0.5;
        }
    }
    score / 16.0
}

impl Learner<'_> {
    fn exact(&self, a: u64) -> f32 {
        if let Some(v) = self.memo.get(a) {
            return v;
        }
        let v = self.table.layers.value(a);
        self.memo.set(a, v);
        v
    }

    fn v(&self, a: u64) -> f32 {
        if self.oracle {
            return self.exact(a);
        }
        match self.store.get(a) {
            Some(v) => v,
            None if self.noisy > 0.0 => (self.exact(a) * (self.noisy * z(a)).exp()).min(1.0),
            None if self.heuristic => self.init * prior(a),
            None => self.init,
        }
    }

    /// Best reply value of pre-move board `b` under the learned values.
    fn best(&self, b: u64) -> f32 {
        if tile_sum(b) > self.max_sum {
            return 0.0;
        }
        let mut best = 0f32;
        for m in 0..4 {
            if let Some((nb, won)) = self.table.solver.apply(b, m) {
                best = best.max(if won { 1.0 } else { self.v(nb) });
            }
        }
        best
    }

    /// Expectation over spawns of the best reply: the Bellman backup of afterstate `a`.
    fn backup(&self, a: u64) -> f32 {
        let (mut n, mut total) = (0, 0f64);
        for i in 0..16 {
            if (a >> (4 * i)) & 15 == 0 {
                n += 1;
                total += 0.9 * self.best(a | 1 << (4 * i)) as f64 + 0.1 * self.best(a | 2 << (4 * i)) as f64;
            }
        }
        (total / n as f64) as f32
    }

    /// One game from pre-move board `b`, learning as it goes. True on success.
    fn trial(&self, mut b: u64, rng: &mut SmallRng, path: &mut Vec<u64>) -> bool {
        path.clear();
        let mut moves = 0u64;
        let won = loop {
            if tile_sum(b) > self.max_sum {
                break false;
            }
            // Greedy on learned values, ties broken at random.
            let (mut best, mut pick, mut ties) = (-1f32, None, 0);
            for m in 0..4 {
                let Some((nb, won)) = self.table.solver.apply(b, m) else { continue };
                let q = if won {
                    1.0
                } else if self.lookahead {
                    self.backup(nb)
                } else {
                    self.v(nb)
                };
                if q > best {
                    (best, pick, ties) = (q, Some((nb, won)), 1);
                } else if q == best {
                    ties += 1;
                    if rng.gen_range(0..ties) == 0 {
                        pick = Some((nb, won));
                    }
                }
            }
            let Some((a, won)) = pick else { break false };
            moves += 1;
            if won {
                break true;
            }
            if self.learn {
                self.store.set(a, self.backup(a));
            }
            path.push(a);
            let empty: Vec<usize> = (0..16).filter(|&i| (a >> (4 * i)) & 15 == 0).collect();
            let c = empty[rng.gen_range(0..empty.len())];
            b = a | (if rng.gen_range(0..10) == 0 { 2 } else { 1 }) << (4 * c);
        };
        MOVES.fetch_add(moves, Ordering::Relaxed);
        if let Some(seen) = &self.seen {
            for (kind, set) in seen.iter().enumerate() {
                let keys: Vec<u64> = path.iter().map(|&a| recur_key(kind, a, self.table.layout)).collect();
                let hits = keys.iter().filter(|&&k| set.get(k).is_some()).count() as u64;
                RECUR[kind][0].fetch_add(hits, Ordering::Relaxed);
                RECUR[kind][1].fetch_add(keys.len() as u64, Ordering::Relaxed);
                for k in keys {
                    set.set(k, 0.0);
                }
            }
        }
        for &a in path.iter().rev().filter(|_| self.learn) {
            self.store.set(a, self.backup(a));
        }
        won
    }
}

/// A plausible L11 board: the table's big tiles, a 2048 in one of its seeded cells, and
/// 3-7 small tiles (2..64) summing to at most 96, in the table's orientation.
fn start(rng: &mut SmallRng, layout: u64, twos: &[u64]) -> u64 {
    loop {
        let mut b = layout | twos[rng.gen_range(0..twos.len())];
        let k = rng.gen_range(3..=7);
        let mut sum = 0;
        for _ in 0..k {
            let free: Vec<usize> = (0..16).filter(|&i| (b >> (4 * i)) & 15 == 0).collect();
            let c = free[rng.gen_range(0..free.len())];
            let r = rng.gen_range(1..=6u64);
            sum += 1 << r;
            b |= r << (4 * c);
        }
        if sum <= 96 {
            return b;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |name: &str, default: &str| -> String {
        args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.to_string())
    };
    let table = Table::open(std::path::Path::new(&arg("--table", "/home/ubuntu/tables/l11semi"))).unwrap();
    let max_sum: u32 = arg("--max-sum", "66560").parse().unwrap();
    let trials: u64 = arg("--trials", "1000000").parse().unwrap();
    let threads: usize = arg("--threads", "12").parse().unwrap();
    let init: f32 = arg("--init", "1.0").parse().unwrap();
    let window: u64 = arg("--window", "20000").parse().unwrap();
    let max_states: usize = arg("--max-states", "1500000000").parse().unwrap();
    let evals: usize = arg("--eval", "2000").parse().unwrap();

    // The table was seeded with a 2048 at cells 13 or 7 of this frame (endgame --extra).
    let given = 0xfe00dc0000000000u64;
    let t = (0..8).find(|&t| transform(t, given) == table.layout).expect("layout frame");
    let twos: Vec<u64> = [13, 7].iter().map(|&c| transform(t, 11u64 << (4 * c)) & !table.layout).collect();

    // Exact optimum of the start distribution, from the table.
    let mut rng = SmallRng::seed_from_u64(7);
    let t0 = Instant::now();
    let opt: f64 = (0..evals)
        .map(|_| {
            let b = start(&mut rng, table.layout, &twos);
            let pr: Vec<(usize, Option<u64>)> = (0..4)
                .filter_map(|m| table.solver.apply(b, m).map(|(nb, won)| (m, (!won).then_some(nb))))
                .collect();
            best_probe(&pr, |a| table.layers.value(a)).map_or(0.0, |x| x.0) as f64
        })
        .sum::<f64>()
        / evals as f64;
    eprintln!("exact optimum over {evals} starts: {:.2}% ({:.0}s)", 100.0 * opt, t0.elapsed().as_secs_f64());
    println!("# optimum {:.4}", opt);
    println!("# trials success_window states trials_per_s moves_per_trial recur_exact recur_mask256 recur_mask64");

    let store = Store::new();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let learner = Learner {
        table: &table,
        store: &store,
        max_sum,
        init,
        heuristic: flag("--heuristic"),
        lookahead: flag("--lookahead"),
        learn: !flag("--no-learn"),
        oracle: flag("--oracle"),
        seen: flag("--recur").then(|| (0..RECUR_KINDS).map(|_| Store::new()).collect()),
        noisy: arg("--noisy", "0").parse().unwrap(),
        memo: Store::new(),
    };
    let next = AtomicU64::new(0);
    let log = Mutex::new((0u64, 0u64, Instant::now()));
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        for th in 0..threads {
            let (learner, next, log, stop, twos) = (&learner, &next, &log, &stop, &twos);
            s.spawn(move || {
                let mut rng = SmallRng::seed_from_u64(1000 + th as u64);
                let mut path = Vec::new();
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= trials || stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let won = learner.trial(start(&mut rng, learner.table.layout, twos), &mut rng, &mut path);
                    let mut l = log.lock().unwrap();
                    l.0 += 1;
                    l.1 += won as u64;
                    if l.0 % window == 0 {
                        let states = learner.store.len();
                        // Share of this window's visits already seen in an earlier trial, per key.
                        let recur: Vec<String> = RECUR
                            .iter()
                            .map(|r| {
                                let (h, n) = (r[0].swap(0, Ordering::Relaxed), r[1].swap(0, Ordering::Relaxed));
                                format!("{:.4}", h as f64 / n.max(1) as f64)
                            })
                            .collect();
                        println!(
                            "{} {:.4} {} {:.0} {:.1} {}",
                            l.0,
                            l.1 as f64 / window as f64,
                            states,
                            window as f64 / l.2.elapsed().as_secs_f64(),
                            MOVES.swap(0, Ordering::Relaxed) as f64 / window as f64,
                            recur.join(" ")
                        );
                        use std::io::Write;
                        std::io::stdout().flush().unwrap();
                        l.1 = 0;
                        l.2 = Instant::now();
                        if states > max_states {
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
}
