//! The 65536 player (macroxue search + the semi-free L11 endgame table, docs/65k.md) with
//! all of its knowledge read from ScyllaDB, streamed live to a web dashboard (web/arena.html).
//! Game threads keep nothing local but the binary: macroxue's tables arrive chunk by chunk
//! on first use, the endgame table one block per lookup.
//!
//!   SCYLLA_HOSTS=172.31.45.72 arena            # then open http://localhost:8048
//!
//! Environment: GAMES (concurrent games, default 12), MAX_GAMES (threads, default 64),
//! DEPTH (7), DEPTH_AFTER ("11,3"), SPOTLIGHT_GAMES (6), PORT (8048), FIRST_SEED (1),
//! NETWORK ("early": n-tuple network in ScyllaDB playing 2-ply until the first tile of rank
//! NETWORK_UNTIL, 14 = 16384; "" = off).
//! The player keeps no table data and computes no table entries: each decision reads the
//! entries it needs; entries not in ScyllaDB are counted as misses and left to the search.

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::{Html, IntoResponse};
use axum::routing::get;
use g2048_worker::endgame_db::{EndgameDb, ReadStats};
use g2048_worker::ntuple_db::NtupleDb;
use g2048_worker::memory::env;
use g2048_worker::stats::LAT_N;
use g2048_worker::xue::{suggest_move, Cache, Game, Source, Tables, Tuple, T10, T11};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::broadcast;

const PAGE: &str = include_str!("../../../web/arena.html");
/// Move sources, as shown on the dashboard.
const SOURCES: [&str; 6] = ["search", "lookup", "table", "cascade", "network", "chain"];
/// Chain tables: large tiles start at 64; near-tied table moves are split by search at this depth.
const CHAIN_MIN_RANK: u8 = 6;
const CHAIN_TIE_DEPTH: i32 = 3;
/// game::MOVES (up, down, left, right) -> xue move numbering (up, left, right, down).
const GAME_TO_XUE: [i32; 4] = [0, 3, 1, 2];
const ARROWS: [&str; 4] = ["U", "L", "R", "D"];

/// Everything the game threads report, read once per second by the ticker.
#[derive(Default)]
struct Counters {
    moves: [AtomicU64; 6],
    games: AtomicU64,
    /// Games by max tile rank.
    tiles: [AtomicU64; 20],
    /// Games that reached L11 (every tile 32768..2048) / the L11 table.
    reached_l11: AtomicU64,
    best_score: AtomicU64,
}

struct Shared {
    db: EndgameDb,
    /// The early-game network and the rank that hands games over to the search.
    net: Option<NtupleDb>,
    net_until: i32,
    t: Tables,
    depth: i32,
    depth_after: (i32, i32),
    target: AtomicU32,
    paused: AtomicBool,
    spot_delay_ms: AtomicU32,
    n_spot: usize,
    next_seed: AtomicU32,
    c: Counters,
    active: AtomicU32,
    spot: Mutex<Vec<Value>>,
    history: Mutex<VecDeque<Value>>,
    tx: broadcast::Sender<String>,
    server: Mutex<Value>,
    t0: Instant,
}

fn ranks(bb: u64) -> [bool; 16] {
    let mut have = [false; 16];
    for i in 0..16 {
        have[((bb >> (4 * i)) & 15) as usize] = true;
    }
    have
}

/// Game thread `slot`: plays games while the slot is within the target concurrency.
fn game_thread(sh: Arc<Shared>, slot: usize, rt: tokio::runtime::Handle) {
    let mut cache = Cache::new();
    let mut after_cache = Cache::new();
    loop {
        while sh.paused.load(Relaxed) || slot >= sh.target.load(Relaxed) as usize {
            std::thread::sleep(Duration::from_millis(200));
        }
        let seed = sh.next_seed.fetch_add(1, Relaxed);
        let mut g = Game::new(seed);
        sh.active.fetch_add(1, Relaxed);
        let (mut after_on, mut in_l11) = (false, false);
        // Handed over from the network to the search (latched once the tile appears).
        let mut handed = sh.net.is_none();
        // Source of the move `first` decided, if it did (the table or the cascade search).
        let decided: std::cell::Cell<Option<(usize, f32)>> = Default::default();
        let spot = slot < sh.n_spot;
        g.play(
            &sh.t,
            sh.depth,
            &mut cache,
            |b| {
                while sh.paused.load(Relaxed) {
                    std::thread::sleep(Duration::from_millis(200));
                }
                decided.set(None);
                handed |= b.max_rank() >= sh.net_until;
                if !handed {
                    let gb: g2048_worker::game::Board = std::array::from_fn(|i| b.b[i % 4][i / 4] as u8);
                    if let Ok(Some((m, v))) = rt.block_on(sh.net.as_ref().unwrap().best_move(&gb)) {
                        decided.set(Some((4, v)));
                        return Some((v, GAME_TO_XUE[m]));
                    }
                }
                let bb = b.bitboard()?;
                let have = ranks(bb);
                if !in_l11 && (11..16).all(|r| have[r]) {
                    in_l11 = true;
                    sh.c.reached_l11.fetch_add(1, Relaxed);
                }
                // Latch before the table answers: its success merges the level's tiles away.
                after_on |= (sh.depth_after.0 as usize..16).all(|r| have[r]);
                if let Some((p, m)) = rt.block_on(sh.db.suggest(bb)).unwrap_or(None).filter(|x| x.0 > 0.0) {
                    decided.set(Some((2, p)));
                    return Some((p, m as i32));
                }
                if after_on {
                    let mut m = 0i32;
                    let (_, h) = suggest_move(&sh.t, b, sh.depth_after.1, &mut after_cache, &mut m);
                    decided.set(Some((3, h)));
                    return Some((h, m));
                }
                // macroxue's lookup tables, then the chain tables, then (returning None) the search.
                let p = g2048_worker::xue::params();
                let (mut m11, mut m10) = (0i32, 0i32);
                let p11 = sh.t.t11.suggest(b, &mut m11);
                if p11 > p.t11 {
                    decided.set(Some((1, p11)));
                    return Some((p11, m11));
                }
                let p10 = sh.t.t10.suggest(b, &mut m10);
                if p10 > p.t10 {
                    decided.set(Some((1, p10)));
                    return Some((p10, m10));
                }
                if let Ok(Some(vals)) = rt.block_on(sh.db.chain_values(bb, CHAIN_MIN_RANK)) {
                    let best = vals.iter().map(|v| v.0).fold(0f32, f32::max);
                    if best > 0.0 {
                        let near: Vec<usize> = vals.iter().filter(|v| v.0 >= best - 0.001).map(|v| v.1).collect();
                        let m = if near.len() == 1 {
                            near[0]
                        } else {
                            // A shallow search scores every root move; keep the best near-tied one.
                            let mut mm = 0i32;
                            let _ = g2048_worker::xue::search_fast(b, CHAIN_TIE_DEPTH, &mut after_cache, &mut mm);
                            let sc = g2048_worker::xue::last_root_scores();
                            *near.iter().max_by_key(|&&m| sc[m]).unwrap()
                        };
                        decided.set(Some((5, best)));
                        return Some((best, m as i32));
                    }
                }
                None
            },
            |g, m, src, prob| {
                if m < 0 {
                    return;
                }
                let (k, prob) = match (decided.get(), src) {
                    (Some(d), _) => d,
                    (None, Source::Search) => (0, prob),
                    (None, _) => (1, prob),
                };
                sh.c.moves[k].fetch_add(1, Relaxed);
                if spot {
                    publish(&sh, slot, seed, g, Some((m as usize, k, prob)));
                    let ms = sh.spot_delay_ms.load(Relaxed);
                    if ms > 0 {
                        std::thread::sleep(Duration::from_millis(ms as u64));
                    }
                }
            },
        );
        let (score, rank) = (g.score().max(0) as u64, g.board.max_rank() as usize);
        sh.c.games.fetch_add(1, Relaxed);
        sh.c.tiles[rank.min(19)].fetch_add(1, Relaxed);
        sh.c.best_score.fetch_max(score, Relaxed);
        sh.active.fetch_sub(1, Relaxed);
        if spot {
            publish(&sh, slot, seed, &g, None);
            std::thread::sleep(Duration::from_millis(1500));
        }
    }
}

/// Send a spotlight board to the dashboard (`mv` = (move, source, value), None = game over).
fn publish(sh: &Shared, slot: usize, seed: u32, g: &Game, mv: Option<(usize, usize, f32)>) {
    let board: Vec<Vec<u64>> =
        (0..4).map(|y| (0..4).map(|x| g.board.b[x][y]).map(|r| if r > 0 { 1u64 << r } else { 0 }).collect()).collect();
    let f = json!({
        "type": "spot", "slot": slot, "seed": seed, "board": board, "score": g.score(), "turn": g.moves,
        "max": 1u64 << g.board.max_rank(),
        "path": mv.map_or("over", |(_, k, _)| SOURCES[k]),
        "move": mv.map(|(m, _, _)| ARROWS[m]),
        // Table moves: the exact probability of completing the endgame from here.
        "prob": mv.and_then(|(_, k, p)| (k == 2).then_some(p)),
    });
    let s = f.to_string();
    sh.spot.lock().unwrap()[slot] = f;
    let _ = sh.tx.send(s);
}

/// Identifies this server build to open dashboards (they reload when it changes): a hash of
/// the embedded page and the binary's modification time.
fn build_id() -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    PAGE.hash(&mut h);
    if let Ok(t) = std::env::current_exe().and_then(|p| std::fs::metadata(p)?.modified()) {
        t.hash(&mut h);
    }
    format!("{:016x}", h.finish())
}

fn pct(hist: &[u64], q: f64) -> Option<f64> {
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return None;
    }
    let mut acc = 0;
    for (i, &c) in hist.iter().enumerate() {
        acc += c;
        if acc as f64 >= q * total as f64 {
            return Some((10e-6 * 1.2f64.powi(i as i32) * 1000.0 * 1000.0).round() / 1000.0);
        }
    }
    None
}

fn net_reads(sh: &Shared) -> u64 {
    sh.net.as_ref().map_or(0, |n| n.stats.reads.load(Relaxed))
}

fn status(sh: &Shared) -> Value {
    json!({
        "concurrency": sh.target.load(Relaxed), "paused": sh.paused.load(Relaxed),
        "spot_delay_ms": sh.spot_delay_ms.load(Relaxed), "depth": sh.depth,
        "depth_after": format!("{},{}", sh.depth_after.0, sh.depth_after.1),
        "scylla": env("SCYLLA_HOSTS", "127.0.0.1"),
        "network": sh.net.as_ref().map(|_| format!("2-ply until {}", 1u64 << sh.net_until)),
        "tables": sh.db.tables.iter().map(|t| json!({"layout": format!("{:016x}", t.layout), "states": t.states()})).collect::<Vec<_>>(),
    })
}

fn summary(sh: &Shared) -> Value {
    let tiles: serde_json::Map<String, Value> = (0..20)
        .filter_map(|r| {
            let n = sh.c.tiles[r].load(Relaxed);
            (n > 0).then(|| ((1u64 << r).to_string(), json!(n)))
        })
        .collect();
    json!({
        "games": sh.c.games.load(Relaxed), "tiles": tiles, "reached_l11": sh.c.reached_l11.load(Relaxed),
        "best_score": sh.c.best_score.load(Relaxed),
        "moves": SOURCES.iter().enumerate().map(|(k, s)| (s.to_string(), json!(sh.c.moves[k].load(Relaxed)))).collect::<serde_json::Map<_, _>>(),
        "reads": {"table": sh.db.stats.reads.load(Relaxed), "lookup": sh.db.tuple_stats.reads.load(Relaxed), "network": net_reads(sh)},
        "errors": sh.db.stats.errors.load(Relaxed) + sh.db.tuple_stats.errors.load(Relaxed),
        "misses": sh.db.tuple_stats.misses.load(Relaxed),
    })
}

/// Once per second: rates, client latency, server latency; broadcast a tick.
async fn ticker(sh: Arc<Shared>) {
    let mut last = Instant::now();
    let mut prev_moves = [0u64; 6];
    let mut prev_reads = [0u64; 3];
    let mut prev_games = 0;
    loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let dt = last.elapsed().as_secs_f64();
        last = Instant::now();
        let moves: Vec<u64> = (0..SOURCES.len()).map(|k| sh.c.moves[k].load(Relaxed)).collect();
        let reads = [sh.db.stats.reads.load(Relaxed), sh.db.tuple_stats.reads.load(Relaxed), net_reads(&sh)];
        let games = sh.c.games.load(Relaxed);
        let (ht, hl) = (sh.db.stats.take_hist(), sh.db.tuple_stats.take_hist());
        let hn = sh.net.as_ref().map_or(vec![0; LAT_N], |n| n.stats.take_hist());
        let all: Vec<u64> = (0..LAT_N).map(|i| ht[i] + hl[i] + hn[i]).collect();
        let mut point = json!({
            "t": (sh.t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "mps": SOURCES.iter().enumerate().map(|(k, s)| (s.to_string(), json!(((moves[k] - prev_moves[k]) as f64 / dt).round()))).collect::<serde_json::Map<_, _>>(),
            "reads_s": {
                "table": ((reads[0] - prev_reads[0]) as f64 / dt).round(),
                "lookup": ((reads[1] - prev_reads[1]) as f64 / dt).round(),
                "network": ((reads[2] - prev_reads[2]) as f64 / dt).round(),
            },
            "network_p99": pct(&hn, 0.99),
            "read_p50": pct(&all, 0.5), "read_p99": pct(&all, 0.99),
            "table_p99": pct(&ht, 0.99), "lookup_p99": pct(&hl, 0.99),
            "games_min": ((games - prev_games) as f64 / dt * 60.0 * 100.0).round() / 100.0,
            "active": sh.active.load(Relaxed),
        });
        if let (Value::Object(p), Value::Object(s)) = (&mut point, sh.server.lock().unwrap().clone()) {
            p.extend(s);
        }
        prev_moves.copy_from_slice(&moves);
        prev_reads = reads;
        prev_games = games;
        {
            let mut h = sh.history.lock().unwrap();
            h.push_back(point.clone());
            if h.len() > 7200 {
                h.pop_front();
            }
        }
        let msg = json!({"type": "tick", "point": point, "summary": summary(&sh), "status": status(&sh)});
        let _ = sh.tx.send(msg.to_string());
    }
}

/// Server-side read latency from ScyllaDB's Prometheus endpoint (SCYLLA_METRICS_URL, default
/// http://<first SCYLLA_HOSTS>:9180/metrics), p50/p99 over each 2 s interval.
async fn scrape_server(sh: Arc<Shared>) {
    let host = env("SCYLLA_HOSTS", "127.0.0.1").split(',').next().unwrap().trim().to_string();
    let url = env("SCYLLA_METRICS_URL", &format!("http://{host}:9180/metrics"));
    let Some(rest) = url.strip_prefix("http://") else { return };
    let (addr, path) = rest.split_once('/').map_or((rest.to_string(), "/".to_string()), |(a, p)| (a.to_string(), format!("/{p}")));
    let mut prev: Option<Vec<(f64, f64)>> = None;
    loop {
        let got = async {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut s = tokio::net::TcpStream::connect(&addr).await?;
            s.write_all(format!("GET {path} HTTP/1.0\r\nHost: {addr}\r\n\r\n").as_bytes()).await?;
            let mut body = String::new();
            s.read_to_string(&mut body).await?;
            anyhow::Ok(body)
        };
        match tokio::time::timeout(Duration::from_secs(3), got).await {
            Ok(Ok(body)) => {
                let cur: Vec<(f64, f64)> = body
                    .lines()
                    .filter(|l| {
                        l.starts_with("scylla_storage_proxy_coordinator_read_latency_bucket{")
                            && l.contains("scheduling_group_name=\"sl:default\"")
                    })
                    .filter_map(|l| {
                        let le = l.split("le=\"").nth(1)?.split('"').next()?;
                        let v = l.rsplit(' ').next()?;
                        Some((le.parse().ok()?, v.parse().ok()?))
                    })
                    .collect();
                if let Some(p) = &prev {
                    if p.len() == cur.len() && !cur.is_empty() {
                        let delta: Vec<(f64, f64)> = cur.iter().zip(p).map(|(c, p)| (c.0, c.1 - p.1)).collect();
                        let q = |q: f64| {
                            let total = delta.last()?.1;
                            (total > 0.0).then(|| delta.iter().find(|d| d.1 >= q * total).map(|d| d.0 / 1000.0)).flatten()
                        };
                        *sh.server.lock().unwrap() = json!({"srv_read_p50": q(0.5), "srv_read_p99": q(0.99)});
                    }
                }
                prev = Some(cur);
            }
            _ => *sh.server.lock().unwrap() = json!({}),
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

async fn ws_handler(ws: WebSocketUpgrade, State(sh): State<Arc<Shared>>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| client(socket, sh))
}

async fn client(mut ws: WebSocket, sh: Arc<Shared>) {
    let mut rx = sh.tx.subscribe();
    let hello = json!({
        "type": "hello", "build": build_id(), "history": sh.history.lock().unwrap().iter().collect::<Vec<_>>(),
        "status": status(&sh), "summary": summary(&sh),
        "spot": sh.spot.lock().unwrap().iter().filter(|f| !f.is_null()).collect::<Vec<_>>(), "n_spotlight": sh.n_spot,
    });
    if ws.send(Message::Text(hello.to_string().into())).await.is_err() {
        return;
    }
    loop {
        tokio::select! {
            msg = rx.recv() => match msg {
                Ok(m) => if ws.send(Message::Text(m.into())).await.is_err() { return },
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => return,
            },
            cmd = ws.recv() => match cmd {
                Some(Ok(Message::Text(t))) => command(&sh, &t),
                Some(Ok(_)) => {}
                _ => return,
            },
        }
    }
}

fn command(sh: &Shared, text: &str) {
    let Ok(cmd) = serde_json::from_str::<Value>(text) else { return };
    let max = env("MAX_GAMES", "64").parse::<u32>().unwrap_or(64);
    match cmd["op"].as_str() {
        Some("concurrency") => sh.target.store((cmd["value"].as_u64().unwrap_or(0) as u32).min(max), Relaxed),
        Some("pause") => sh.paused.store(true, Relaxed),
        Some("resume") => sh.paused.store(false, Relaxed),
        Some("spot_delay") => sh.spot_delay_ms.store((cmd["ms"].as_u64().unwrap_or(0) as u32).min(2000), Relaxed),
        _ => return,
    }
    let _ = sh.tx.send(json!({"type": "status", "status": status(sh)}).to_string());
}

/// Prometheus text format: cumulative moves, games, tiles and ScyllaDB reads.
async fn metrics(State(sh): State<Arc<Shared>>) -> String {
    let mut out = String::from("# TYPE arena_moves_total counter\n");
    for (k, s) in SOURCES.iter().enumerate() {
        out += &format!("arena_moves_total{{source=\"{s}\"}} {}\n", sh.c.moves[k].load(Relaxed));
    }
    out += &format!("# TYPE arena_games_total counter\narena_games_total {}\n", sh.c.games.load(Relaxed));
    out += "# TYPE arena_games_by_max_tile counter\n";
    for r in 0..20 {
        let n = sh.c.tiles[r].load(Relaxed);
        if n > 0 {
            out += &format!("arena_games_by_max_tile{{tile=\"{}\"}} {n}\n", 1u64 << r);
        }
    }
    out += &format!("# TYPE arena_reached_l11_total counter\narena_reached_l11_total {}\n", sh.c.reached_l11.load(Relaxed));
    out += "# TYPE arena_scylla_reads_total counter\n";
    let mut kinds: Vec<(&str, &ReadStats)> = vec![("table", &sh.db.stats), ("lookup", &*sh.db.tuple_stats)];
    if let Some(n) = &sh.net {
        kinds.push(("network", &n.stats));
    }
    for (kind, st) in kinds {
        out += &format!("arena_scylla_reads_total{{kind=\"{kind}\"}} {}\n", st.reads.load(Relaxed));
        out += &format!("arena_scylla_read_errors_total{{kind=\"{kind}\"}} {}\n", st.errors.load(Relaxed));
        out += &format!("arena_scylla_read_seconds_total{{kind=\"{kind}\"}} {}\n", st.read_us.load(Relaxed) as f64 / 1e6);
        out += &format!("arena_scylla_misses_total{{kind=\"{kind}\"}} {}\n", st.misses.load(Relaxed));
    }
    out
}

fn main() -> anyhow::Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()?;
    let t0 = Instant::now();
    let db = rt.block_on(EndgameDb::connect())?;
    let src = |f| rt.block_on(db.tuple_source(f, rt.handle().clone()));
    let t = Tables {
        t11: Tuple::remote(src(Tuple::<T11>::file())?, false),
        t10: Tuple::remote(src(Tuple::<T10>::file())?, false),
    };
    eprintln!("connected in {:.1}s: {} endgame table(s) in ScyllaDB", t0.elapsed().as_secs_f64(), db.tables.len());
    let net_name = env("NETWORK", "early");
    let net = if net_name.is_empty() { None } else { Some(rt.block_on(NtupleDb::connect(db.session(), &net_name))?) };
    let da: Vec<i32> = env("DEPTH_AFTER", "11,3").split(',').map(|x| x.parse().unwrap()).collect();
    let n_spot: usize = env("SPOTLIGHT_GAMES", "6").parse()?;
    let max_games: usize = env("MAX_GAMES", "64").parse()?;
    let sh = Arc::new(Shared {
        db,
        net,
        net_until: env("NETWORK_UNTIL", "14").parse()?,
        t,
        depth: env("DEPTH", "7").parse()?,
        depth_after: (da[0], da[1]),
        target: AtomicU32::new(env("GAMES", "12").parse()?),
        paused: AtomicBool::new(false),
        spot_delay_ms: AtomicU32::new(env("SPOTLIGHT_DELAY_MS", "0").parse()?),
        n_spot,
        next_seed: AtomicU32::new(env("FIRST_SEED", "1").parse()?),
        c: Counters::default(),
        active: AtomicU32::new(0),
        spot: Mutex::new(vec![Value::Null; n_spot]),
        history: Mutex::new(VecDeque::new()),
        tx: broadcast::channel(4096).0,
        server: Mutex::new(json!({})),
        t0: Instant::now(),
    });
    for slot in 0..max_games {
        let (sh, h) = (sh.clone(), rt.handle().clone());
        std::thread::Builder::new().stack_size(1 << 30).spawn(move || game_thread(sh, slot, h))?;
    }
    rt.block_on(async {
        tokio::spawn(ticker(sh.clone()));
        tokio::spawn(scrape_server(sh.clone()));
        let app = axum::Router::new()
            .route("/", get(|| async { Html(PAGE) }))
            .route("/ws", get(ws_handler))
            .route("/metrics", get(metrics))
            .with_state(sh);
        let port = env("PORT", "8048");
        let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{port}")).await?;
        eprintln!("dashboard on http://localhost:{port}");
        axum::serve(listener, app).await?;
        anyhow::Ok(())
    })
}
