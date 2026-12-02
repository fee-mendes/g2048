//! An n-tuple network (trained offline by `train`) served from ScyllaDB, playing with a
//! 2-ply expectimax like `train eval --depth 2`: each decision lists the boards at the
//! leaves (every move, spawn and reply), reads the distinct weights they need in one
//! concurrent batch, and keeps nothing between decisions.

use crate::endgame_db::{create_schema, ReadStats, KEYSPACE};
use crate::game::{slide, Board};
use crate::ntuple::{Feature, Features};
use anyhow::{bail, Context, Result};
use futures::future::join_all;
use futures::{StreamExt, TryStreamExt};
use scylla::client::session::Session;
use scylla::statement::prepared::PreparedStatement;
use std::collections::HashMap;
use std::io::Read;
use std::sync::Arc;
use std::time::Instant;

/// Shape of a network: tuple set, stages (weights per largest tile, as in train.rs:
/// stage = log2(largest tile) - 10, capped), tuples per stage, weights per tuple.
#[derive(Clone)]
struct Layout {
    tuples: String,
    stages: usize,
    n_tuples: usize,
    size: usize,
}

impl Layout {
    fn new(tuples: &str, stages: usize) -> Self {
        let t = crate::ntuple::tuples(tuples);
        Layout { tuples: tuples.to_string(), stages, n_tuples: t.len(), size: 1usize << (4 * t[0].len()) }
    }

    /// "4x6" (one stage) or "4x6/4", as stored in ntuple_nets.tuples.
    fn parse(s: &str) -> Self {
        match s.split_once('/') {
            Some((t, n)) => Layout::new(t, n.parse().unwrap()),
            None => Layout::new(s, 1),
        }
    }

    fn describe(&self) -> String {
        if self.stages == 1 { self.tuples.clone() } else { format!("{}/{}", self.tuples, self.stages) }
    }

    fn stage(&self, b: &Board) -> usize {
        (*b.iter().max().unwrap() as usize).saturating_sub(10).min(self.stages - 1)
    }
}

/// A network file written by `train`, with every weight resolved as train.rs reads it:
/// a weight a stage never touched reads the stage below; untouched in stage 0 = 0.
fn read_net(path: &str) -> Result<(Layout, Vec<f32>)> {
    let mut f = std::io::BufReader::new(std::fs::File::open(path).with_context(|| path.to_string())?);
    let mut header = Vec::new();
    let mut byte = [0u8; 1];
    while f.read(&mut byte)? == 1 && byte[0] != b'\n' {
        header.push(byte[0]);
    }
    let header = String::from_utf8_lossy(&header).to_string();
    let parts: Vec<&str> = header.split_whitespace().collect();
    if parts.len() != 3 || parts[0] != "g2048-ntuple" {
        bail!("{path}: not a network file ({header:?})");
    }
    let layout = Layout::new(parts[1], parts[2].parse()?);
    let mut raw = Vec::new();
    f.read_to_end(&mut raw)?;
    let per_stage = layout.n_tuples * layout.size;
    if raw.len() != layout.stages * per_stage * 4 {
        bail!("{path}: {} weight bytes, expected {}", raw.len(), layout.stages * per_stage * 4);
    }
    let mut w: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    for i in 0..w.len() {
        if w[i].is_nan() {
            w[i] = if i < per_stage { 0.0 } else { w[i - per_stage] };
        }
    }
    Ok((layout, w))
}

/// Load a network file written by `train` as network `name`. Rows are keyed (net, tuple,
/// pattern) with tuple = stage * tuples per stage + tuple; zero weights are not stored.
pub async fn load(session: &Session, path: &str, name: &str, concurrency: usize) -> Result<()> {
    create_schema(session).await?;
    let (layout, w) = read_net(path)?;
    let tuples = layout.describe();
    let size = layout.size;
    let rows: Vec<(i8, i32, f32)> = w
        .iter()
        .enumerate()
        .filter(|(_, &v)| v != 0.0)
        .map(|(i, &v)| ((i / size) as i8, (i % size) as i32, v))
        .collect();
    session
        .query_unpaged(
            format!("INSERT INTO {KEYSPACE}.ntuple_nets (name, tuples, weights, complete) VALUES (?, ?, ?, false)"),
            (name, &tuples, rows.len() as i64),
        )
        .await?;
    let mut q = session
        .prepare(format!("INSERT INTO {KEYSPACE}.ntuple_weights (net, tuple, pattern, weight) VALUES (?, ?, ?, ?)"))
        .await?;
    q.set_is_idempotent(true);
    eprintln!("{path}: {} weights ({tuples}) -> network {name:?}", rows.len());
    let t0 = Instant::now();
    let q = &q;
    futures::stream::iter(rows.iter().enumerate())
        .map(|(k, &(t, p, w))| async move {
            let mut tries = 0;
            loop {
                match session.execute_unpaged(q, (name, t, p, w)).await {
                    Ok(_) => break,
                    Err(e) if tries < 8 => {
                        tries += 1;
                        tokio::time::sleep(std::time::Duration::from_millis(200 << tries)).await;
                        eprintln!("weight {t}/{p}: {e}; retrying");
                    }
                    Err(e) => return Err(anyhow::Error::from(e)),
                }
            }
            if (k + 1) % 5_000_000 == 0 {
                eprintln!("{} weights ({:.0}/s)", k + 1, (k + 1) as f64 / t0.elapsed().as_secs_f64());
            }
            Ok(())
        })
        .buffer_unordered(concurrency)
        .try_collect::<()>()
        .await?;
    session
        .query_unpaged(format!("UPDATE {KEYSPACE}.ntuple_nets SET complete = true WHERE name = ?"), (name,))
        .await?;
    eprintln!("loaded {} weights in {:.0}s", rows.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

struct Reply {
    gain: f32,
    leaf: usize,
}

/// One 2-ply decision: every move, spawn and reply, and the features of the leaves.
struct Plan {
    /// (move, gain, empty cells, spawns: [(prob, replies)])
    moves: Vec<(usize, f32, usize, Vec<(f32, Vec<Reply>)>)>,
    leaf_feats: Vec<Vec<Feature>>,
}

impl Plan {
    fn new(feats: &Features, layout: &Layout, b: &Board) -> Option<Plan> {
        let mut leaves: Vec<Board> = Vec::new();
        let mut moves = Vec::new();
        for m in 0..4 {
            let (after, gain) = slide(b, m);
            if after == *b {
                continue;
            }
            let empty: Vec<usize> = (0..16).filter(|&i| after[i] == 0).collect();
            let mut spawns = Vec::with_capacity(2 * empty.len());
            for &i in &empty {
                for (e, p) in [(1u8, 0.9f32), (2u8, 0.1f32)] {
                    let mut s = after;
                    s[i] = e;
                    let mut replies = Vec::new();
                    for m2 in 0..4 {
                        let (nx, g) = slide(&s, m2);
                        if nx != s {
                            replies.push(Reply { gain: g as f32, leaf: leaves.len() });
                            leaves.push(nx);
                        }
                    }
                    spawns.push((p, replies));
                }
            }
            moves.push((m, gain as f32, empty.len(), spawns));
        }
        if moves.is_empty() {
            return None;
        }
        // Feature (tuple, pattern) of a leaf in its stage: tuple += stage * tuples per stage.
        let leaf_feats = leaves
            .iter()
            .map(|l| {
                let off = (layout.stage(l) * layout.n_tuples) as i8;
                feats.of(l).into_iter().map(|(t, p)| (t + off, p)).collect()
            })
            .collect();
        Some(Plan { moves, leaf_feats })
    }

    fn wanted(&self) -> Vec<Feature> {
        let mut want: Vec<Feature> = self.leaf_feats.iter().flatten().copied().collect();
        want.sort_unstable();
        want.dedup();
        want
    }

    /// Value of every legal move (same arithmetic as `decide`).
    fn values(&self, w: impl Fn(Feature) -> f32) -> Vec<(usize, f32)> {
        let value = |leaf: usize| -> f32 { self.leaf_feats[leaf].iter().map(|&f| w(f)).sum() };
        self.moves
            .iter()
            .map(|(m, gain, n_empty, spawns)| {
                let mut total = 0f32;
                for (p, replies) in spawns {
                    let r = replies.iter().map(|r| r.gain + value(r.leaf)).fold(f32::NEG_INFINITY, f32::max);
                    total += p * if r.is_finite() { r } else { 0.0 };
                }
                (*m, gain + total / *n_empty as f32)
            })
            .collect()
    }

    /// Same arithmetic, in the same order, as train.rs `search` / `chance`.
    fn decide(&self, w: impl Fn(Feature) -> f32) -> (usize, f32) {
        let value = |leaf: usize| -> f32 { self.leaf_feats[leaf].iter().map(|&f| w(f)).sum() };
        let mut best: Option<(usize, f32)> = None;
        for (m, gain, n_empty, spawns) in &self.moves {
            let mut total = 0f32;
            for (p, replies) in spawns {
                let r = replies.iter().map(|r| r.gain + value(r.leaf)).fold(f32::NEG_INFINITY, f32::max);
                total += p * if r.is_finite() { r } else { 0.0 };
            }
            let v = gain + total / *n_empty as f32;
            if best.is_none_or(|x| v > x.1) {
                best = Some((*m, v));
            }
        }
        best.unwrap()
    }
}

/// The same network from its file, in memory (offline measurements; plays identically).
pub struct LocalNet {
    feats: Features,
    layout: Layout,
    w: Vec<f32>,
}

impl LocalNet {
    pub fn open(path: &str) -> Result<Self> {
        let (layout, w) = read_net(path)?;
        Ok(LocalNet { feats: Features::new(&layout.tuples), layout, w })
    }

    fn indices(&self, b: &Board) -> Vec<usize> {
        let off = self.layout.stage(b) * self.layout.n_tuples;
        self.feats.of(b).into_iter().map(|(t, p)| (off + t as usize) * self.layout.size + p as usize).collect()
    }

    /// V(b): the network's value of afterstate `b`.
    pub fn value(&self, b: &Board) -> f32 {
        self.indices(b).into_iter().map(|i| self.w[i]).sum()
    }

    /// Add `delta` to every weight of afterstate `b`.
    pub fn add(&mut self, b: &Board, delta: f32) {
        for i in self.indices(b) {
            self.w[i] += delta;
        }
    }

    pub fn features_per_board(&self) -> usize {
        self.feats.count()
    }

    /// The distinct weights a 2-ply decision on `b` reads.
    pub fn wanted(&self, b: &Board) -> Vec<Feature> {
        Plan::new(&self.feats, &self.layout, b).map_or(Vec::new(), |p| p.wanted())
    }

    /// 2-ply value of every legal move (game::MOVES numbering).
    pub fn move_values(&self, b: &Board) -> Vec<(usize, f32)> {
        let size = self.layout.size;
        Plan::new(&self.feats, &self.layout, b).map_or(Vec::new(), |p| p.values(|(t, pat)| self.w[t as usize * size + pat as usize]))
    }

    pub fn best_move(&self, b: &Board) -> Option<(usize, f32)> {
        let size = self.layout.size;
        Plan::new(&self.feats, &self.layout, b).map(|p| p.decide(|(t, pat)| self.w[t as usize * size + pat as usize]))
    }
}

/// A network in ScyllaDB, as a player reads it.
pub struct NtupleDb {
    session: Arc<Session>,
    q: PreparedStatement,
    /// Many patterns of one tuple per request (`pattern IN ?`), up to IN_BATCH keys.
    q_in: PreparedStatement,
    /// Read weights with IN batches (NTUPLE_IN=1, the default) or one request per weight.
    batched: bool,
    /// Requests sent (each IN batch counts once; `stats.reads` counts weights).
    pub requests: std::sync::atomic::AtomicU64,
    name: String,
    feats: Features,
    layout: Layout,
    pub stats: ReadStats,
}

impl NtupleDb {
    /// Network `name` (complete in ScyllaDB, else an error).
    pub async fn connect(session: Arc<Session>, name: &str) -> Result<Self> {
        let row = session
            .query_unpaged(format!("SELECT tuples, complete FROM {KEYSPACE}.ntuple_nets WHERE name = ?"), (name,))
            .await?
            .into_rows_result()?
            .maybe_first_row::<(String, Option<bool>)>()?;
        let Some((tuples, Some(true))) = row else { bail!("network {name:?} is not loaded into ScyllaDB") };
        let mut q = session
            .prepare(format!("SELECT weight FROM {KEYSPACE}.ntuple_weights WHERE net = ? AND tuple = ? AND pattern = ?"))
            .await?;
        q.set_is_idempotent(true);
        let mut q_in = session
            .prepare(format!(
                "SELECT pattern, weight FROM {KEYSPACE}.ntuple_weights WHERE net = ? AND tuple = ? AND pattern IN ?"
            ))
            .await?;
        q_in.set_is_idempotent(true);
        let batched = crate::memory::env("NTUPLE_IN", "1") == "1";
        let layout = Layout::parse(&tuples);
        Ok(NtupleDb { session, q, q_in, batched, requests: Default::default(), name: name.to_string(), feats: Features::new(&layout.tuples), layout, stats: ReadStats::default() })
    }

    /// Weights of `patterns` of one tuple in one request (absent rows read as 0).
    async fn weights_in(&self, t: i8, patterns: Vec<i32>) -> Result<Vec<(Feature, f32)>> {
        let start = Instant::now();
        self.requests.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let res = self.session.execute_unpaged(&self.q_in, (&self.name, t, &patterns)).await;
        self.stats.record(start, &res);
        let rows = res?.into_rows_result()?;
        let mut found: HashMap<i32, f32> = HashMap::with_capacity(patterns.len());
        for r in rows.rows::<(i32, f32)>()? {
            let (p, w) = r?;
            found.insert(p, w);
        }
        // Count every weight asked for as a read, as in the one-request-per-weight path.
        self.stats.reads.fetch_add(patterns.len() as u64 - 1, std::sync::atomic::Ordering::Relaxed);
        Ok(patterns.into_iter().map(|p| ((t, p), found.get(&p).copied().unwrap_or(0.0))).collect())
    }

    async fn weight(&self, (t, p): Feature) -> Result<f32> {
        self.requests.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let start = Instant::now();
        let res = self.session.execute_unpaged(&self.q, (&self.name, t, p)).await;
        self.stats.record(start, &res);
        Ok(res?.into_rows_result()?.maybe_first_row::<(f32,)>()?.map_or(0.0, |(w,)| w))
    }

    /// Best move (index into game::MOVES: up, down, left, right) by 2-ply expectimax, and
    /// its value; None if no move is legal.
    pub async fn best_move(&self, b: &Board) -> Result<Option<(usize, f32)>> {
        let Some(plan) = Plan::new(&self.feats, &self.layout, b) else { return Ok(None) };
        // The distinct weights of every leaf, read in one concurrent batch.
        let want = plan.wanted();
        let mut w: HashMap<Feature, f32> = HashMap::with_capacity(want.len());
        if self.batched {
            // Grouped by tuple, at most IN_BATCH patterns per request (ScyllaDB's default
            // max_partition_key_restrictions_per_query is 100).
            const IN_BATCH: usize = 100;
            let mut by_tuple: HashMap<i8, Vec<i32>> = HashMap::new();
            for (t, p) in want {
                by_tuple.entry(t).or_default().push(p);
            }
            let reqs = by_tuple
                .into_iter()
                .flat_map(|(t, ps)| ps.chunks(IN_BATCH).map(|c| (t, c.to_vec())).collect::<Vec<_>>());
            for r in join_all(reqs.map(|(t, ps)| self.weights_in(t, ps))).await {
                w.extend(r?);
            }
        } else {
            let got = join_all(want.iter().map(|&f| self.weight(f))).await;
            for (f, v) in want.into_iter().zip(got) {
                w.insert(f, v?);
            }
        }
        Ok(Some(plan.decide(|f| w[&f])))
    }

    /// Distinct weights one decision needs (for sizing the read load).
    pub fn reads_for(&self, b: &Board) -> usize {
        Plan::new(&self.feats, &self.layout, b).map_or(0, |p| p.wanted().len())
    }
}
