//! Offline teacher for the 2048 pattern memory: TD(0) on afterstates, many games in
//! parallel (Hogwild: all threads update one shared weight table), no ScyllaDB.
//!
//!   cargo run --release --bin train -- train --tuples 4x6 --games 200000 --out models/teacher.bin
//!   ... train --init models/teacher.bin --games 2000000 --save-every 100000 --out models/teacher.bin   (resume)
//!   cargo run --release --bin train -- eval  --weights models/teacher.bin --depth 3 --games 200
//!
//! Weights: dense f32 tables, one per (stage, tuple), indexed by the pattern (4 bits per
//! cell). Stage = which big tile the board holds (0: below 2048, 1: 2048, 2: 4096, 3: 8192+
//! with --stages 4): each stage learns its own weights, the known fix for the plateau right
//! at 2048. A stage's untouched weight reads through to the stage below ("weight promotion"),
//! so a new stage starts from what the previous one knows.
//! Evaluation plays with k-ply expectimax (k = our moves: 1 = greedy, like training).

use g2048_worker::game::{slide, Board, Game};
use g2048_worker::ntuple::{tuples, Features};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

struct Net {
    tuple_set: String,
    stages: usize,
    n_tuples: usize,
    size: usize,              // 16^cells per table
    cells: Vec<(usize, Vec<usize>)>,
    w: Vec<AtomicU32>,        // f32 bits
    touched: Vec<AtomicBool>, // per weight: written at least once (weight promotion)
}

impl Net {
    fn new(tuple_set: &str, stages: usize) -> Net {
        let f = Features::new(tuple_set);
        let n_tuples = tuples(tuple_set).len();
        let size = 1usize << (4 * tuples(tuple_set)[0].len());
        let cells = f.cells().iter().map(|(t, c)| (*t as usize, c.clone())).collect();
        let n = stages * n_tuples * size;
        Net {
            tuple_set: tuple_set.into(),
            stages,
            n_tuples,
            size,
            cells,
            w: (0..n).map(|_| AtomicU32::new(0)).collect(),
            touched: (0..n).map(|_| AtomicBool::new(false)).collect(),
        }
    }

    fn stage(&self, b: &Board) -> usize {
        let m = *b.iter().max().unwrap() as usize;
        m.saturating_sub(10).min(self.stages - 1) // exponent 11 = 2048
    }

    fn index(&self, stage: usize, t: usize, pattern: usize) -> usize {
        (stage * self.n_tuples + t) * self.size + pattern
    }

    /// Indices of the board's features in its stage.
    fn features(&self, b: &Board, out: &mut Vec<usize>) {
        out.clear();
        let s = self.stage(b);
        for (t, cells) in &self.cells {
            let mut p = 0usize;
            for &c in cells {
                p = (p << 4) | b[c].min(15) as usize;
            }
            out.push(self.index(s, *t, p));
        }
    }

    /// Weight with promotion: an untouched stage-s weight reads the stage below.
    fn weight(&self, mut i: usize) -> f32 {
        let per_stage = self.n_tuples * self.size;
        loop {
            if self.touched[i].load(Ordering::Relaxed) || i < per_stage {
                return f32::from_bits(self.w[i].load(Ordering::Relaxed));
            }
            i -= per_stage;
        }
    }

    fn value(&self, b: &Board, buf: &mut Vec<usize>) -> f32 {
        self.features(b, buf);
        buf.iter().map(|&i| self.weight(i)).sum()
    }

    fn update(&self, feats: &[usize], delta: f32) {
        for &i in feats {
            let cur = if self.touched[i].swap(true, Ordering::Relaxed) {
                f32::from_bits(self.w[i].load(Ordering::Relaxed))
            } else {
                self.weight_below(i)
            };
            self.w[i].store((cur + delta).to_bits(), Ordering::Relaxed);
        }
    }

    fn weight_below(&self, i: usize) -> f32 {
        let per_stage = self.n_tuples * self.size;
        if i < per_stage { f32::from_bits(self.w[i].load(Ordering::Relaxed)) } else { self.weight(i - per_stage) }
    }

    fn save(&self, path: &str) -> std::io::Result<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(f, "g2048-ntuple {} {}", self.tuple_set, self.stages)?;
        for i in 0..self.w.len() {
            let v = if self.touched[i].load(Ordering::Relaxed) { self.weight(i) } else { f32::NAN };
            f.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    fn load(path: &str) -> std::io::Result<Net> {
        let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut header = Vec::new();
        let mut byte = [0u8; 1];
        while f.read(&mut byte)? == 1 && byte[0] != b'\n' {
            header.push(byte[0]);
        }
        let h = String::from_utf8_lossy(&header).to_string();
        let parts: Vec<&str> = h.split_whitespace().collect();
        let net = Net::new(parts[1], parts[2].parse().unwrap());
        let mut buf = [0u8; 4];
        for i in 0..net.w.len() {
            f.read_exact(&mut buf)?;
            let v = f32::from_le_bytes(buf);
            if !v.is_nan() {
                net.w[i].store(v.to_bits(), Ordering::Relaxed);
                net.touched[i].store(true, Ordering::Relaxed);
            }
        }
        Ok(net)
    }
}

/// Best move by gain + V(afterstate) (1-ply); returns (move, gain + value, afterstate features).
fn greedy(net: &Net, b: &Board, buf: &mut Vec<usize>) -> Option<(usize, f32, Vec<usize>)> {
    let mut best: Option<(usize, f32, Vec<usize>)> = None;
    for m in 0..4 {
        let (after, gain) = slide(b, m);
        if after != *b {
            let v = gain as f32 + net.value(&after, buf);
            if best.as_ref().map_or(true, |x| v > x.1) {
                best = Some((m, v, buf.clone()));
            }
        }
    }
    best
}

/// Expected value of an afterstate with `depth` more of our moves (0 = V).
fn chance(net: &Net, after: &Board, depth: u32, buf: &mut Vec<usize>) -> f32 {
    if depth == 0 {
        return net.value(after, buf);
    }
    let empty: Vec<usize> = (0..16).filter(|&i| after[i] == 0).collect();
    if empty.is_empty() {
        return 0.0;
    }
    let mut b = *after;
    let mut total = 0.0;
    for &i in &empty {
        for (e, p) in [(1u8, 0.9f32), (2u8, 0.1f32)] {
            b[i] = e;
            let mut best = f32::NEG_INFINITY;
            for m in 0..4 {
                let (nx, g) = slide(&b, m);
                if nx != b {
                    best = best.max(g as f32 + chance(net, &nx, depth - 1, buf));
                }
            }
            total += p * if best.is_finite() { best } else { 0.0 };
        }
        b[i] = 0;
    }
    total / empty.len() as f32
}

fn search(net: &Net, b: &Board, depth: u32, buf: &mut Vec<usize>) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for m in 0..4 {
        let (after, gain) = slide(b, m);
        if after != *b {
            let v = gain as f32 + chance(net, &after, depth - 1, buf);
            if best.map_or(true, |x| v > x.1) {
                best = Some((m, v));
            }
        }
    }
    best.map(|x| x.0)
}

fn arg(args: &[String], name: &str, default: &str) -> String {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or(default.into())
}

fn report(label: &str, scores: &mut Vec<u64>, tiles: &[u64], secs: f64, moves: u64) {
    scores.sort();
    let n = scores.len().max(1) as f64;
    let avg = scores.iter().sum::<u64>() as f64 / n;
    let reach = |t: u64| 100.0 * tiles.iter().filter(|&&x| x >= t).count() as f64 / n;
    println!(
        "{label} games={} avg={:.0} median={} 2048={:.1}% 4096={:.1}% 8192={:.1}% 16384={:.1}% 32768={:.1}% ({:.0}s, {:.0} moves/s)",
        scores.len(), avg, scores.get(scores.len() / 2).unwrap_or(&0), reach(2048), reach(4096), reach(8192),
        reach(16384), reach(32768), secs, moves as f64 / secs.max(1e-9)
    );
}

fn train(args: &[String]) {
    let init = arg(args, "--init", "");
    let net = Arc::new(if init.is_empty() {
        Net::new(&arg(args, "--tuples", "4x6"), arg(args, "--stages", "1").parse().unwrap())
    } else {
        eprintln!("resuming from {init}");
        Net::load(&init).unwrap()
    });
    let save_every: u64 = arg(args, "--save-every", "0").parse().unwrap();
    let games: u64 = arg(args, "--games", "100000").parse().unwrap();
    let threads: usize = arg(args, "--threads", &std::thread::available_parallelism().unwrap().get().to_string()).parse().unwrap();
    let alpha: f32 = arg(args, "--alpha", "0.1").parse().unwrap();
    let every: u64 = arg(args, "--every", "10000").parse().unwrap();
    let out = arg(args, "--out", "models/teacher.bin");
    // --starts FILE: every game starts from a saved board (all but every 10th, which
    // `eval --starts` holds out) instead of an empty one.
    let starts_path = arg(args, "--starts", "");
    let starts: Arc<Vec<Board>> = Arc::new(if starts_path.is_empty() {
        Vec::new()
    } else {
        read_starts(&starts_path).into_iter().enumerate().filter(|(i, _)| i % 10 != 0).map(|x| x.1).collect()
    });
    let n_feat = net.cells.len() as f32;
    let step = alpha / n_feat;
    eprintln!("training {} x {} stages, {} weights ({} MB), {} threads, alpha {}", net.tuple_set, net.stages,
              net.w.len(), net.w.len() * 5 / 1_000_000, threads, alpha);
    let done = Arc::new(AtomicU64::new(0));
    let moves = Arc::new(AtomicU64::new(0));
    let window = Arc::new(std::sync::Mutex::new((Vec::<u64>::new(), Vec::<u64>::new())));
    let t0 = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|tid| {
            let (net, done, moves, window) = (net.clone(), done.clone(), moves.clone(), window.clone());
            let (out, starts) = (out.clone(), starts.clone());
            std::thread::spawn(move || {
                let mut rng = SmallRng::seed_from_u64(tid as u64 * 7919 + 1 + std::process::id() as u64);
                let mut buf = Vec::with_capacity(64);
                loop {
                    let gi = done.fetch_add(1, Ordering::Relaxed);
                    if gi >= games {
                        break;
                    }
                    let mut g = Game::new(rng.gen());
                    if !starts.is_empty() {
                        g.board = starts[rng.gen_range(0..starts.len())];
                    }
                    let mut prev: Option<(Vec<usize>, f32)> = None;
                    let mut n = 0u64;
                    loop {
                        match greedy(&net, &g.board, &mut buf) {
                            None => {
                                if let Some((pf, pv)) = &prev {
                                    net.update(pf, step * (0.0 - pv));
                                }
                                break;
                            }
                            Some((m, total, feats)) => {
                                let (after, gain) = slide(&g.board, m);
                                let v_after = total - gain as f32;
                                if let Some((pf, pv)) = &prev {
                                    net.update(pf, step * (total - pv));
                                }
                                let _ = after;
                                prev = Some((feats, v_after));
                                g.play(m);
                                n += 1;
                            }
                        }
                    }
                    moves.fetch_add(n, Ordering::Relaxed);
                    let mut w = window.lock().unwrap();
                    w.0.push(g.score);
                    w.1.push(g.max_tile());
                    if (gi + 1) % every == 0 {
                        let (mut s, t) = std::mem::take(&mut *w);
                        drop(w);
                        report(&format!("[{:>9}]", gi + 1), &mut s, &t, t0.elapsed().as_secs_f64(), moves.load(Ordering::Relaxed));
                    }
                    if save_every > 0 && (gi + 1) % save_every == 0 {
                        net.save(&out).unwrap(); // checkpoint: the run can be stopped any time
                        eprintln!("checkpoint {} games -> {out}", gi + 1);
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    net.save(&out).unwrap();
    eprintln!("saved {out}");
}

fn eval(args: &[String]) {
    let net = Arc::new(Net::load(&arg(args, "--weights", "models/teacher.bin")).unwrap());
    let depth: u32 = arg(args, "--depth", "1").parse().unwrap();
    let games: u64 = arg(args, "--games", "200").parse().unwrap();
    let threads: usize = arg(args, "--threads", &std::thread::available_parallelism().unwrap().get().to_string()).parse().unwrap();
    // --starts FILE: play from the held-out saved boards (every 10th), --games in total.
    let starts_path = arg(args, "--starts", "");
    let starts: Arc<Vec<Board>> = Arc::new(if starts_path.is_empty() {
        Vec::new()
    } else {
        read_starts(&starts_path).into_iter().enumerate().filter(|(i, _)| i % 10 == 0).map(|x| x.1).collect()
    });
    let done = Arc::new(AtomicU64::new(0));
    let moves = Arc::new(AtomicU64::new(0));
    let results = Arc::new(std::sync::Mutex::new((Vec::<u64>::new(), Vec::<u64>::new())));
    let t0 = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let (net, done, moves, results) = (net.clone(), done.clone(), moves.clone(), results.clone());
            let starts = starts.clone();
            std::thread::spawn(move || {
                let mut buf = Vec::with_capacity(64);
                loop {
                    let gi = done.fetch_add(1, Ordering::Relaxed);
                    if gi >= games {
                        break;
                    }
                    let mut g = Game::new(1_000_000 + gi); // same seeds for every depth
                    if !starts.is_empty() {
                        g.board = starts[gi as usize % starts.len()];
                    }
                    let mut n = 0u64;
                    while let Some(m) = search(&net, &g.board, depth, &mut buf) {
                        g.play(m);
                        n += 1;
                    }
                    moves.fetch_add(n, Ordering::Relaxed);
                    let mut r = results.lock().unwrap();
                    r.0.push(g.score);
                    r.1.push(g.max_tile());
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let (mut s, t) = std::mem::take(&mut *results.lock().unwrap());
    report(&format!("depth {depth}"), &mut s, &t, t0.elapsed().as_secs_f64(), moves.load(Ordering::Relaxed));
}

/// Engine-computed facts about the board a move produces (what Laya reads, Tetris-style).
fn facts(after: &Board, gain: u32) -> serde_json::Value {
    let empty = after.iter().filter(|&&e| e == 0).count();
    let top = *after.iter().max().unwrap();
    let corner = [0, 3, 12, 15].iter().any(|&i| after[i] == top);
    let mut merges = 0;
    let mut mono = 0i32; // ordered neighbour pairs along rows/columns, best direction per line
    for r in 0..4 {
        let (mut inc, mut dec) = (0, 0);
        for c in 0..3 {
            let (a, b) = (after[4 * r + c], after[4 * r + c + 1]);
            if a != 0 && a == b { merges += 1; }
            if a <= b { inc += 1; }
            if a >= b { dec += 1; }
        }
        mono += inc.max(dec);
    }
    for c in 0..4 {
        let (mut inc, mut dec) = (0, 0);
        for r in 0..3 {
            let (a, b) = (after[4 * r + c], after[4 * (r + 1) + c]);
            if a != 0 && a == b { merges += 1; }
            if a <= b { inc += 1; }
            if a >= b { dec += 1; }
        }
        mono += inc.max(dec);
    }
    serde_json::json!({"points": gain, "empty": empty, "merges": merges, "corner": corner,
                       "monotonic": mono, "max_tile": 1u64 << top})
}

/// Boards from teacher-played games (k-ply search), every --stride-th move, with each legal
/// move's facts and the teacher's value for it: Laya's training data (JSON lines).
fn dump_laya(args: &[String]) {
    let net = Net::load(&arg(args, "--weights", "models/teacher.bin")).unwrap();
    let depth: u32 = arg(args, "--depth", "2").parse().unwrap();
    let boards: usize = arg(args, "--boards", "20000").parse().unwrap();
    let stride: u64 = arg(args, "--stride", "7").parse().unwrap();
    let out = arg(args, "--out", "models/laya_2048.jsonl");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    let mut rng = SmallRng::seed_from_u64(42);
    let mut buf = Vec::with_capacity(64);
    let (mut written, mut games) = (0usize, 0u64);
    while written < boards {
        let mut g = Game::new(rng.gen());
        let mut n = 0u64;
        games += 1;
        loop {
            let mut opts = Vec::new();
            for m in 0..4 {
                let (after, gain) = slide(&g.board, m);
                if after != g.board {
                    let v = gain as f32 + chance(&net, &after, depth - 1, &mut buf);
                    let name = ["U", "D", "L", "R"][m];
                    opts.push(serde_json::json!({"move": name, "value": v, "facts": facts(&after, gain)}));
                }
            }
            if opts.is_empty() {
                break;
            }
            if n % stride == 0 && opts.len() > 1 && written < boards {
                writeln!(f, "{}", serde_json::json!({"board": g.board.to_vec(), "score": g.score, "options": opts})).unwrap();
                written += 1;
            }
            let best = opts.iter().max_by(|a, b| a["value"].as_f64().partial_cmp(&b["value"].as_f64()).unwrap()).unwrap();
            let m = ["U", "D", "L", "R"].iter().position(|x| *x == best["move"].as_str().unwrap()).unwrap();
            g.play(m);
            n += 1;
        }
    }
    eprintln!("wrote {written} boards from {games} teacher games (depth {depth}) to {out}");
}

/// Boards from 2-ply teacher games with, per legal move, its facts, its 1-ply value and its
/// 3-ply value: what trusting the fast 1-ply move would cost here ("regret", in 3-ply value).
/// Data for deciding when to escalate from 1-ply to deeper search (JSON lines).
fn dump_escalate(args: &[String]) {
    let net = Net::load(&arg(args, "--weights", "models/teacher.bin")).unwrap();
    let boards: usize = arg(args, "--boards", "20000").parse().unwrap();
    let stride: u64 = arg(args, "--stride", "60").parse().unwrap();
    let deep: u32 = arg(args, "--deep", "3").parse().unwrap();
    let out = arg(args, "--out", "models/escalate.jsonl");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    let mut rng = SmallRng::seed_from_u64(7);
    let mut buf = Vec::with_capacity(64);
    let (mut written, mut games) = (0usize, 0u64);
    let t0 = Instant::now();
    while written < boards {
        let mut g = Game::new(rng.gen());
        games += 1;
        let mut n = 0u64;
        while let Some(m2) = search(&net, &g.board, 2, &mut buf) {
            if n % stride == 0 && written < boards {
                let mut opts = Vec::new();
                for m in 0..4 {
                    let (after, gain) = slide(&g.board, m);
                    if after != g.board {
                        let v1 = gain as f32 + net.value(&after, &mut buf);
                        let vd = gain as f32 + chance(&net, &after, deep - 1, &mut buf);
                        let name = ["U", "D", "L", "R"][m];
                        opts.push(serde_json::json!({"move": name, "v1": v1, "vdeep": vd, "facts": facts(&after, gain)}));
                    }
                }
                if opts.len() > 1 {
                    writeln!(f, "{}", serde_json::json!({"board": g.board.to_vec(), "score": g.score, "options": opts})).unwrap();
                    written += 1;
                }
            }
            g.play(m2);
            n += 1;
        }
    }
    eprintln!("wrote {written} boards from {games} games in {:.0}s to {out}", t0.elapsed().as_secs_f64());
}

/// Warm-start the live memory: TRUNCATE g2048.ntuple, then write every trained weight as a
/// counter (round(weight * WEIGHT_SCALE)), for TUPLES=<this net's tuples>. Uses the same
/// SCYLLA_* environment as the worker. Single-stage nets only (the live worker has no stages).
fn import(args: &[String]) {
    use futures::stream::{self, StreamExt};
    use scylla::value::Counter;
    let net = Net::load(&arg(args, "--weights", "models/teacher.bin")).unwrap();
    assert_eq!(net.stages, 1, "the live worker reads single-stage weights");
    let scale: f64 = arg(args, "--scale", "1000").parse().unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let session = g2048_worker::memory::connect_session().await.unwrap();
        session.query_unpaged("TRUNCATE g2048.ntuple", &[]).await.unwrap();
        let q = session.prepare("UPDATE g2048.ntuple SET weight = weight + ? WHERE tuple = ? AND pattern = ?").await.unwrap();
        let rows: Vec<(i8, i32, i64)> = (0..net.w.len())
            .filter(|&i| net.touched[i].load(Ordering::Relaxed))
            .map(|i| ((i / net.size) as i8, (i % net.size) as i32, (net.weight(i) as f64 * scale).round() as i64))
            .filter(|r| r.2 != 0)
            .collect();
        eprintln!("importing {} weights ({} tuples) into g2048.ntuple", rows.len(), net.tuple_set);
        let t0 = Instant::now();
        let done = AtomicU64::new(0);
        stream::iter(rows.iter())
            .for_each_concurrent(256, |&(t, p, w)| {
                let (q, session, done) = (&q, &session, &done);
                async move {
                    session.execute_unpaged(q, (Counter(w), t, p)).await.unwrap();
                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if n % 500_000 == 0 {
                        eprintln!("{n} ({:.0}/s)", n as f64 / t0.elapsed().as_secs_f64());
                    }
                }
            })
            .await;
        eprintln!("imported {} weights in {:.0}s; run the live system with TUPLES={}", rows.len(),
                  t0.elapsed().as_secs_f64(), net.tuple_set);
    });
}


// ---------------------------------------------------------------------------------------
// Restart training: learn V(afterstate) = P(reaching a goal tile) from late-game boards,
// with no formation or score shaping. Episodes start from saved boards ("PHASE..." lines:
// 3 fields, then 16 row-major exponents); reward 1 when a tile of rank --goal appears, 0 on
// death. Every 10th board is held out for evaluation.

fn read_starts(path: &str) -> Vec<Board> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| l.starts_with("PHASE") || l.starts_with("PRE"))
        .map(|l| {
            let f: Vec<u8> = l.split_whitespace().skip(3).map(|x| x.parse().unwrap()).collect();
            f.try_into().expect("16 cells")
        })
        .collect()
}

fn has(b: &Board, rank: u8) -> bool {
    b.iter().any(|&e| e == rank)
}

/// Value of an afterstate for the goal: 1 if it holds the goal tile, else V.
fn goal_value(net: &Net, after: &Board, goal: u8, buf: &mut Vec<usize>) -> f32 {
    if has(after, goal) { 1.0 } else { net.value(after, buf) }
}

/// Expected success of an afterstate with `depth` more of our moves.
fn goal_chance(net: &Net, after: &Board, goal: u8, depth: u32, buf: &mut Vec<usize>) -> f32 {
    if has(after, goal) {
        return 1.0;
    }
    if depth == 0 {
        return net.value(after, buf).clamp(0.0, 1.0);
    }
    let empty: Vec<usize> = (0..16).filter(|&i| after[i] == 0).collect();
    let mut b = *after;
    let mut total = 0.0;
    for &i in &empty {
        for (e, p) in [(1u8, 0.9f32), (2u8, 0.1f32)] {
            b[i] = e;
            let mut best = 0f32;
            for m in 0..4 {
                let (nx, _) = slide(&b, m);
                if nx != b {
                    best = best.max(goal_chance(net, &nx, goal, depth - 1, buf));
                }
            }
            total += p * best;
        }
        b[i] = 0;
    }
    total / empty.len().max(1) as f32
}

fn goal_move(net: &Net, b: &Board, goal: u8, depth: u32, buf: &mut Vec<usize>) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for m in 0..4 {
        let (after, _) = slide(b, m);
        if after != *b {
            let v = goal_chance(net, &after, goal, depth - 1, buf);
            if best.map_or(true, |x| v > x.1) {
                best = Some((m, v));
            }
        }
    }
    best.map(|x| x.0)
}

fn restart(args: &[String]) {
    let init = arg(args, "--init", "");
    let net = Arc::new(if init.is_empty() {
        Net::new(&arg(args, "--tuples", "4x6"), 1)
    } else {
        Net::load(&init).unwrap()
    });
    let starts = Arc::new(read_starts(&arg(args, "--starts", "")));
    let train_idx: Arc<Vec<usize>> = Arc::new((0..starts.len()).filter(|i| i % 10 != 0).collect());
    let goal: u8 = arg(args, "--goal", "11").parse().unwrap();
    let episodes: u64 = arg(args, "--episodes", "1000000").parse().unwrap();
    let threads: usize = arg(args, "--threads", "16").parse().unwrap();
    let alpha: f32 = arg(args, "--alpha", "0.01").parse().unwrap();
    let every: u64 = arg(args, "--every", "100000").parse().unwrap();
    let out = arg(args, "--out", "models/restart.bin");
    let step = alpha / net.cells.len() as f32;
    eprintln!("restart training: {} starts ({} train), goal rank {goal}, {episodes} episodes, alpha {alpha}", starts.len(), train_idx.len());
    let done = Arc::new(AtomicU64::new(0));
    let wins = Arc::new(AtomicU64::new(0));
    let moves = Arc::new(AtomicU64::new(0));
    let t0 = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|tid| {
            let (net, starts, train_idx, done, wins, moves) =
                (net.clone(), starts.clone(), train_idx.clone(), done.clone(), wins.clone(), moves.clone());
            std::thread::spawn(move || {
                let mut rng = SmallRng::seed_from_u64(tid as u64 * 7919 + 17);
                let mut buf = Vec::with_capacity(64);
                loop {
                    let ep = done.fetch_add(1, Ordering::Relaxed);
                    if ep >= episodes {
                        break;
                    }
                    let mut g = Game::new(rng.gen());
                    g.board = starts[train_idx[rng.gen_range(0..train_idx.len())]];
                    let mut prev: Option<(Vec<usize>, f32)> = None;
                    let mut n = 0u64;
                    let won = loop {
                        // Best move by goal value of the afterstate.
                        let mut best: Option<(usize, f32, Board)> = None;
                        for m in 0..4 {
                            let (after, _) = slide(&g.board, m);
                            if after != g.board {
                                let v = goal_value(&net, &after, goal, &mut buf);
                                if best.as_ref().map_or(true, |x| v > x.1) {
                                    best = Some((m, v, after));
                                }
                            }
                        }
                        let Some((m, v, after)) = best else {
                            if let Some((pf, pv)) = &prev {
                                net.update(pf, step * (0.0 - pv));
                            }
                            break false;
                        };
                        if let Some((pf, pv)) = &prev {
                            net.update(pf, step * (v - pv));
                        }
                        if has(&after, goal) {
                            break true;
                        }
                        net.features(&after, &mut buf);
                        prev = Some((buf.clone(), net.value(&after, &mut buf.clone())));
                        g.play(m);
                        n += 1;
                    };
                    moves.fetch_add(n, Ordering::Relaxed);
                    // wins packs (episodes << 32 | wins) of the current report window.
                    let w = wins.fetch_add((1 << 32) | won as u64, Ordering::Relaxed) + ((1 << 32) | won as u64);
                    if (ep + 1) % every == 0 {
                        wins.fetch_sub(w, Ordering::Relaxed);
                        println!(
                            "[{:>10}] training success {:.2}% over the last {} ({:.0}s, {:.0} moves/s)",
                            ep + 1,
                            100.0 * (w & 0xffff_ffff) as f64 / (w >> 32).max(1) as f64,
                            w >> 32,
                            t0.elapsed().as_secs_f64(),
                            moves.load(Ordering::Relaxed) as f64 / t0.elapsed().as_secs_f64()
                        );
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    net.save(&out).unwrap();
    eprintln!("saved {out}");
}

/// Success rate of k-ply goal expectimax on the held-out starts (each played --repeat times).
fn restart_eval(args: &[String]) {
    let net = Arc::new(Net::load(&arg(args, "--weights", "models/restart.bin")).unwrap());
    let starts = read_starts(&arg(args, "--starts", ""));
    let eval: Arc<Vec<Board>> = Arc::new(starts.iter().enumerate().filter(|(i, _)| i % 10 == 0).map(|x| *x.1).collect());
    let goal: u8 = arg(args, "--goal", "11").parse().unwrap();
    let depth: u32 = arg(args, "--depth", "2").parse().unwrap();
    let repeat: usize = arg(args, "--repeat", "10").parse().unwrap();
    let threads: usize = arg(args, "--threads", "16").parse().unwrap();
    let n = eval.len() * repeat;
    let next = Arc::new(AtomicU64::new(0));
    let wins = Arc::new(AtomicU64::new(0));
    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let (net, eval, next, wins) = (net.clone(), eval.clone(), next.clone(), wins.clone());
            std::thread::spawn(move || {
                let mut buf = Vec::with_capacity(64);
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed) as usize;
                    if k >= n {
                        break;
                    }
                    let mut g = Game::new(1_000_003 * k as u64 + 7);
                    g.board = eval[k % eval.len()];
                    while !has(&g.board, goal) {
                        match goal_move(&net, &g.board, goal, depth, &mut buf) {
                            Some(m) => {
                                g.play(m);
                            }
                            None => break,
                        }
                    }
                    wins.fetch_add(has(&g.board, goal) as u64, Ordering::Relaxed);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let w = wins.load(Ordering::Relaxed) as f64 / n as f64;
    println!("held-out {} boards x {repeat}: success {:.2}% +-{:.2} (depth {depth})", eval.len(), 100.0 * w, 100.0 * (w * (1.0 - w) / n as f64).sqrt());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("train") => train(&args),
        Some("eval") => eval(&args),
        Some("dump-laya") => dump_laya(&args),
        Some("dump-escalate") => dump_escalate(&args),
        Some("import") => import(&args),
        Some("restart") => restart(&args),
        Some("restart-eval") => restart_eval(&args),
        _ => eprintln!("usage: train (train|eval) [--tuples 4x6] [--stages 4] [--games N] [--out|--weights path] [--depth k]"),
    }
}
