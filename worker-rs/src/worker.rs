//! Game worker: plays games, reads/learns n-tuple weights in ScyllaDB, asks the
//! Python main process for Laya decisions. Same behaviour and IPC protocol as
//! loop/worker.py (JSON lines over a local TCP socket):
//!
//!   worker -> main  {"op":"hello","wid"} | {"op":"laya","id","cells","legal","turn"}
//!                   {"op":"stats",...} (reply to flush) | {"op":"spot",...}
//!   main -> worker  {"op":"laya_res","id","move","conf","probs"} | {"op":"flush"}
//!                   {"op":"games","n"} | {"op":"pause"} | {"op":"resume"} | {"op":"reset"}
//!                   {"op":"spot_delay","ms"}

use crate::canonical::{canonical, move_char, to_canonical, to_real, transform};
use crate::game::{slide, Game, MOVES};
use crate::game::legal_moves;
use crate::memory::Memory;
use crate::positions::{position_key, Positions};
use crate::ntuple::{Feature, Features};
use crate::policy::{choose, coverage, td_increments, value, Config, Opt, Path};
use crate::search::{expectation, leaves, Memo};
use crate::stats::{Latency, WorkerStats};
use anyhow::{anyhow, Result};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;

fn env<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

struct LayaAnswer {
    mv: usize, // canonical move
    conf: f64,
    probs: Map<String, Value>,
}

pub struct Worker {
    wid: u32,
    cfg: Config,
    features: Features,
    depth: u32,
    n_spotlight: usize,
    /// Per-move delay of spotlight games in ms; 0 = full speed with frames throttled to ~10/s.
    spot_delay_ms: AtomicU64,
    /// MEMORY=ntuple: pattern weights; MEMORY=positions: whole-board positions (one of them is set).
    memory: Option<Arc<Memory>>,
    positions: Option<Arc<Positions>>,
    epsilon_positions: f64,
    stats: Arc<Mutex<WorkerStats>>,
    lat: Arc<Latency>,
    tx: mpsc::UnboundedSender<String>,
    laya: Mutex<HashMap<u64, oneshot::Sender<Result<LayaAnswer>>>>,
    next_id: AtomicU64,
    generation: AtomicU64,
    running: watch::Sender<bool>,
    games: Mutex<HashMap<usize, JoinHandle<()>>>,
}

impl Worker {
    fn send(&self, msg: Value) {
        let _ = self.tx.send(msg.to_string());
    }

    fn active(&self) -> usize {
        self.games.lock().unwrap().values().filter(|h| !h.is_finished()).count()
    }

    fn set_games(self: &Arc<Self>, n: usize) {
        let mut games = self.games.lock().unwrap();
        games.retain(|&slot, h| {
            if slot >= n {
                h.abort();
            }
            slot < n
        });
        for slot in 0..n {
            if games.get(&slot).map_or(true, |h| h.is_finished()) {
                let w = self.clone();
                games.insert(slot, tokio::spawn(async move { w.game_loop(slot).await }));
            }
        }
    }

    async fn game_loop(self: Arc<Self>, slot: usize) {
        let mut rng = SmallRng::from_entropy();
        loop {
            if let Err(e) = self.play_game(slot, &mut rng).await {
                eprintln!("worker {}: game failed: {e}", self.wid);
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
    }

    async fn decide_laya(&self, g: &Game, legal: &[usize]) -> Result<(usize, f64, Map<String, Value>)> {
        // Laya sees the board in canonical orientation, so symmetric boards share one cached answer.
        let (_, sym) = canonical(&g.board);
        let cells = transform(&g.board, sym);
        let clegal: Vec<String> = legal.iter().map(|&m| move_char(to_canonical(m, sym)).to_string()).collect();
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (otx, orx) = oneshot::channel();
        self.laya.lock().unwrap().insert(id, otx);
        self.send(json!({"op": "laya", "id": id, "cells": cells.to_vec(), "legal": clegal, "turn": g.turns}));
        let a = orx.await??;
        let probs = a
            .probs
            .into_iter()
            .map(|(k, v)| {
                let cm = MOVES.iter().position(|c| c.to_string() == k).unwrap_or(0);
                (move_char(to_real(cm, sym)).to_string(), v)
            })
            .collect();
        Ok((to_real(a.mv, sym), a.conf, probs))
    }

    async fn play_game(&self, slot: usize, rng: &mut SmallRng) -> Result<()> {
        if self.positions.is_some() {
            return self.play_game_positions(slot, rng).await;
        }
        let memory = self.memory.as_ref().unwrap();
        let mut g = Game::new(rng.gen());
        let spot = slot < self.n_spotlight;
        let gen = self.generation.load(Ordering::Relaxed);
        let n_feat = self.features.count();
        let mut prev: Option<(Vec<Feature>, f64)> = None; // previous afterstate, for TD
        let mut running = self.running.subscribe();
        let mut last_frame = std::time::Instant::now() - Duration::from_secs(1);
        loop {
            if !*running.borrow() {
                running.wait_for(|r| *r).await?;
            }
            // One option per legal move: its afterstate, the points it scores now, its patterns.
            let mut opts: Vec<(usize, u32, Vec<Feature>)> = Vec::with_capacity(4);
            for m in 0..4 {
                let (after, gain) = slide(&g.board, m);
                if after != g.board {
                    opts.push((m, gain, self.features.of(&after)));
                }
            }
            if opts.is_empty() {
                break;
            }
            // k-ply: every horizon afterstate below each move (spawns x replies, depth - 1 times).
            let mut horizon: HashSet<crate::game::Board> = HashSet::new();
            if self.depth >= 2 {
                for (m, _, _) in &opts {
                    leaves(&slide(&g.board, *m).0, self.depth - 1, &mut horizon);
                }
            }
            let distinct: Vec<Feature> = opts
                .iter()
                .flat_map(|(_, _, fs)| fs.iter().copied())
                .chain(horizon.iter().flat_map(|b| self.features.of(b)))
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            let weights = memory.read_weights(&distinct).await;
            // `options` hold the plain pattern values (what TD learns); `ranked` what the
            // move is chosen on: the same with 1-ply, the expectimax value with k-ply.
            let options: Vec<Opt> = opts
                .iter()
                .map(|(m, gain, fs)| Opt {
                    mv: *m,
                    gain: *gain,
                    value: value(fs, &weights, self.cfg.scale),
                    coverage: coverage(fs, &weights),
                })
                .collect();
            let ranked: Vec<Opt> = if self.depth < 2 {
                options.clone()
            } else {
                let mut memo = Memo::new(|b: &crate::game::Board| value(&self.features.of(b), &weights, self.cfg.scale));
                options
                    .iter()
                    .map(|o| {
                        let after = slide(&g.board, o.mv).0;
                        Opt { value: expectation(&after, self.depth - 1, &mut |b| memo.get(b)), ..*o }
                    })
                    .collect()
            };
            let (choice, mut path) = choose(&ranked, rng, &self.cfg);
            let (i, conf, probs) = match choice {
                Some(c) => (c, None, None),
                None => {
                    // Memory barely knows these boards: ask Laya (via the main process).
                    let legal: Vec<usize> = options.iter().map(|o| o.mv).collect();
                    let (m, c, p) = self.decide_laya(&g, &legal).await?;
                    let i = options.iter().position(|o| o.mv == m).ok_or_else(|| anyhow!("Laya picked an illegal move"))?;
                    (i, Some(c), Some(p))
                }
            };
            let chosen = &options[i];
            // TD(0): the previous afterstate led to (points now + value of this afterstate).
            if let Some((pf, pv)) = &prev {
                if gen == self.generation.load(Ordering::Relaxed) {
                    memory.add(td_increments(pf, *pv, chosen.total(), n_feat, &self.cfg));
                }
            }
            prev = Some((opts[i].2.clone(), chosen.value));
            let (_, moved) = g.play(chosen.mv);
            if !moved {
                path = Path::Fallback; // unreachable: options only hold legal moves
                g.play(options[0].mv);
            }
            self.stats.lock().unwrap().decision(path, g.turns);
            if spot {
                let delay = self.spot_delay_ms.load(Ordering::Relaxed);
                if delay > 0 {
                    self.publish_spot(slot, &g, path.name(), Some(chosen.mv), &ranked, probs, conf);
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                } else if last_frame.elapsed() >= Duration::from_millis(100) {
                    self.publish_spot(slot, &g, path.name(), Some(chosen.mv), &ranked, probs, conf);
                    last_frame = std::time::Instant::now();
                }
            }
        }
        if gen == self.generation.load(Ordering::Relaxed) {
            if let Some((pf, pv)) = &prev {
                // Game over: nothing more to score after the last afterstate.
                memory.add(td_increments(pf, *pv, 0.0, n_feat, &self.cfg));
            }
            self.stats.lock().unwrap().game_done(g.score, g.max_tile());
        }
        if spot {
            self.publish_spot(slot, &g, "over", None, &[], None, None);
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        Ok(())
    }

    /// MEMORY=positions: follow the best recorded outcome for this exact board; when the
    /// board has never been recorded, Laya decides. With probability EPSILON a recorded
    /// board lets Laya try one of the moves not recorded there yet.
    async fn play_game_positions(&self, slot: usize, rng: &mut SmallRng) -> Result<()> {
        let pos = self.positions.as_ref().unwrap();
        let mut g = Game::new(rng.gen());
        let spot = slot < self.n_spotlight;
        let gen = self.generation.load(Ordering::Relaxed);
        let mut traj: Vec<(i64, usize, u64)> = Vec::new(); // (board key, canonical move, score before)
        let mut running = self.running.subscribe();
        let mut last_frame = std::time::Instant::now() - Duration::from_secs(1);
        loop {
            if !*running.borrow() {
                running.wait_for(|r| *r).await?;
            }
            let legal = legal_moves(&g.board);
            if legal.is_empty() {
                break;
            }
            let (key, sym) = position_key(&g.board);
            let recorded = pos.read(key).await; // canonical move -> (plays, summed score)
            let mean = |m: usize| recorded.get(&to_canonical(m, sym)).map(|&(p, s)| s as f64 / p as f64);
            let known: Vec<usize> = legal.iter().copied().filter(|&m| mean(m).is_some()).collect();
            let unknown: Vec<usize> = legal.iter().copied().filter(|&m| mean(m).is_none()).collect();
            let explore = !known.is_empty() && !unknown.is_empty() && rng.gen::<f64>() < self.epsilon_positions;
            let (mv, path, conf, probs) = if known.is_empty() || explore {
                let (m, c, p) = self.decide_laya(&g, if explore { &unknown } else { &legal }).await?;
                (m, if explore { Path::Explore } else { Path::Laya }, Some(c), Some(p))
            } else {
                let best = known.iter().copied().max_by(|&a, &b| mean(a).partial_cmp(&mean(b)).unwrap()).unwrap();
                (best, Path::Memory, None, None)
            };
            traj.push((key, to_canonical(mv, sym), g.score));
            g.play(mv);
            self.stats.lock().unwrap().decision(path, g.turns);
            if spot {
                let delay = self.spot_delay_ms.load(Ordering::Relaxed);
                if delay > 0 || last_frame.elapsed() >= Duration::from_millis(100) {
                    let mem: Map<String, Value> = legal
                        .iter()
                        .map(|&m| {
                            let (plays, _) = recorded.get(&to_canonical(m, sym)).copied().unwrap_or((0, 0));
                            (move_char(m).to_string(), json!({"value": mean(m).map(|v| v.round()), "plays": plays}))
                        })
                        .collect();
                    self.send_frame(slot, &g, path.name(), Some(mv), mem, probs, conf);
                    last_frame = std::time::Instant::now();
                }
                if delay > 0 {
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                }
            }
        }
        if gen == self.generation.load(Ordering::Relaxed) {
            pos.record_game(&traj, g.score).await;
            self.stats.lock().unwrap().game_done(g.score, g.max_tile());
        }
        if spot {
            self.send_frame(slot, &g, "over", None, Map::new(), None, None);
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        Ok(())
    }

    fn publish_spot(
        &self,
        slot: usize,
        g: &Game,
        path: &str,
        mv: Option<usize>,
        options: &[Opt],
        probs: Option<Map<String, Value>>,
        conf: Option<f64>,
    ) {
        let mem: Map<String, Value> = options
            .iter()
            .map(|o| {
                (move_char(o.mv).to_string(),
                 json!({"value": o.total().round(), "gain": o.gain, "coverage": (o.coverage * 100.0).round() / 100.0}))
            })
            .collect();
        self.send_frame(slot, g, path, mv, mem, probs, conf);
    }

    #[allow(clippy::too_many_arguments)]
    fn send_frame(
        &self,
        slot: usize,
        g: &Game,
        path: &str,
        mv: Option<usize>,
        mem: Map<String, Value>,
        probs: Option<Map<String, Value>>,
        conf: Option<f64>,
    ) {
        self.send(json!({
            "op": "spot", "slot": slot, "board": g.tile_values(), "score": g.score, "turn": g.turns,
            "path": path, "move": mv.map(|m| move_char(m).to_string()), "mem": mem,
            "probs": probs, "conf": conf,
        }));
    }

    fn dump(&self) {
        eprintln!(
            "worker {}: {} games, laya pending {}",
            self.wid,
            self.active(),
            self.laya.lock().unwrap().len()
        );
    }

    fn handle(self: &Arc<Self>, msg: Value) {
        match msg["op"].as_str().unwrap_or("") {
            "laya_res" => {
                let id = msg["id"].as_u64().unwrap_or(u64::MAX);
                if let Some(tx) = self.laya.lock().unwrap().remove(&id) {
                    let res = if let Some(e) = msg.get("error") {
                        Err(anyhow!("Laya: {e}"))
                    } else {
                        let m = msg["move"].as_str().unwrap_or("U");
                        Ok(LayaAnswer {
                            mv: MOVES.iter().position(|c| c.to_string() == m).unwrap_or(0),
                            conf: msg["conf"].as_f64().unwrap_or(0.0),
                            probs: msg["probs"].as_object().cloned().unwrap_or_default(),
                        })
                    };
                    let _ = tx.send(res);
                }
            }
            "flush" => {
                let mut m = self.stats.lock().unwrap().flush(&self.lat);
                m.insert("op".into(), json!("stats"));
                m.insert("wid".into(), json!(self.wid));
                m.insert("active".into(), json!(self.active()));
                m.insert("laya_pending".into(), json!(self.laya.lock().unwrap().len()));
                m.insert("lost_callbacks".into(), json!(0));
                self.send(Value::Object(m));
            }
            "games" => self.set_games(msg["n"].as_u64().unwrap_or(0) as usize),
            "spot_delay" => self.spot_delay_ms.store(msg["ms"].as_u64().unwrap_or(25), Ordering::Relaxed),
            "pause" => {
                let _ = self.running.send(false);
            }
            "resume" => {
                let _ = self.running.send(true);
            }
            "reset" => {
                self.generation.fetch_add(1, Ordering::Relaxed);
                if let Some(m) = &self.memory {
                    m.drop_pending();
                }
            }
            _ => {}
        }
    }
}

pub async fn run(wid: u32, port: u16) -> Result<()> {
    let stats = Arc::new(Mutex::new(WorkerStats::default()));
    let lat = Arc::new(Latency::default());
    let (memory, positions) = if std::env::var("MEMORY").as_deref() == Ok("ntuple") {
        let m = Arc::new(Memory::connect(lat.clone(), env("TOTAL_WRITERS", env("RUNNER_PROCS", 1u32))).await?);
        tokio::spawn(m.clone().flusher());
        (Some(m), None)
    } else {
        (None, Some(Arc::new(Positions::connect(lat.clone()).await?)))
    };

    let stream = TcpStream::connect(("127.0.0.1", port)).await?;
    let (rd, mut wr) = stream.into_split();
    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    tokio::spawn(async move {
        while let Some(line) = rx.recv().await {
            if wr.write_all(line.as_bytes()).await.is_err() || wr.write_all(b"\n").await.is_err() {
                break;
            }
        }
    });

    let w = Arc::new(Worker {
        wid,
        cfg: Config {
            epsilon: env("EPSILON", 0.0),
            min_coverage: env("MIN_COVERAGE", 0.5),
            alpha: env("ALPHA", 0.1),
            scale: env("WEIGHT_SCALE", 1000),
        },
        features: Features::new(&std::env::var("TUPLES").unwrap_or_else(|_| "4x4".into())),
        depth: env("SEARCH_DEPTH", 2u32).clamp(1, 4),
        n_spotlight: if wid == 0 { env("SPOTLIGHT_GAMES", 6) } else { 0 },
        spot_delay_ms: AtomicU64::new(env("SPOTLIGHT_DELAY_MS", 25u64)),
        memory,
        positions,
        epsilon_positions: env("EPSILON", 0.05),
        stats,
        lat,
        tx,
        laya: Mutex::new(HashMap::new()),
        next_id: AtomicU64::new(0),
        generation: AtomicU64::new(0),
        running: watch::channel(true).0,
        games: Mutex::new(HashMap::new()),
    });
    w.send(json!({"op": "hello", "wid": wid}));

    // SIGUSR1 from the runner's stall detector: log a summary instead of dying.
    {
        let w = w.clone();
        tokio::spawn(async move {
            let mut sig = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::user_defined1()).unwrap();
            while sig.recv().await.is_some() {
                w.dump();
            }
        });
    }

    let mut lines = BufReader::new(rd).lines();
    // Runs until the main process goes away (EOF or connection reset), then exits quietly.
    while let Ok(Some(line)) = lines.next_line().await {
        if let Ok(msg) = serde_json::from_str::<Value>(&line) {
            w.handle(msg);
        }
    }
    std::process::exit(0);
}
