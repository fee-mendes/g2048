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
use crate::memory::Memory;
use crate::ntuple::{Feature, Features};
use crate::policy::{choose, coverage, td_increments, value, Config, Opt, Path};
use crate::search::{expand, Expansion};
use crate::stats::WorkerStats;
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
    memory: Arc<Memory>,
    stats: Arc<Mutex<WorkerStats>>,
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
            // 2-ply: also every tile spawn after each move and every reply to it.
            let expansions: Vec<Expansion> = if self.depth >= 2 {
                opts.iter().map(|(m, _, _)| expand(&slide(&g.board, *m).0, &self.features)).collect()
            } else {
                Vec::new()
            };
            let distinct: Vec<Feature> = opts
                .iter()
                .flat_map(|(_, _, fs)| fs.iter())
                .chain(expansions.iter().flat_map(|e| e.features()))
                .copied()
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            let weights = self.memory.read_weights(&distinct).await;
            // `options` hold the plain pattern values (what TD learns); `ranked` what the
            // move is chosen on: the same with 1-ply, the expectimax value with 2-ply.
            let options: Vec<Opt> = opts
                .iter()
                .map(|(m, gain, fs)| Opt {
                    mv: *m,
                    gain: *gain,
                    value: value(fs, &weights, self.cfg.scale),
                    coverage: coverage(fs, &weights),
                })
                .collect();
            let ranked: Vec<Opt> = if expansions.is_empty() {
                options.iter().map(|o| Opt { ..*o }).collect()
            } else {
                options
                    .iter()
                    .zip(&expansions)
                    .map(|(o, e)| Opt { value: e.expectation(&weights, self.cfg.scale), ..*o })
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
                    self.memory.add(td_increments(pf, *pv, chosen.total(), n_feat, &self.cfg));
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
                self.memory.add(td_increments(pf, *pv, 0.0, n_feat, &self.cfg));
            }
            self.stats.lock().unwrap().game_done(g.score, g.max_tile());
        }
        if spot {
            self.publish_spot(slot, &g, "over", None, &[], None, None);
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
                let mut m = self.stats.lock().unwrap().flush();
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
                self.memory.drop_pending();
            }
            _ => {}
        }
    }
}

pub async fn run(wid: u32, port: u16) -> Result<()> {
    let stats = Arc::new(Mutex::new(WorkerStats::default()));
    let memory = Arc::new(Memory::connect(stats.clone(), env("RUNNER_PROCS", 1)).await?);
    tokio::spawn(memory.clone().flusher());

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
        depth: env("SEARCH_DEPTH", 2u32).clamp(1, 2),
        n_spotlight: if wid == 0 { env("SPOTLIGHT_GAMES", 6) } else { 0 },
        spot_delay_ms: AtomicU64::new(env("SPOTLIGHT_DELAY_MS", 25u64)),
        memory,
        stats,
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
