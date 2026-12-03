//! Play games with the macroxue/2048-ai port (see src/xue.rs), many games in parallel
//! sharing one copy of the lookup tables. Output matches `2048b` (so outputs/report.sh
//! works on it): one report per game, with "game# N" identifying the seed.
//!
//!   xue -d 3 -i 1000 --threads 16 --tables /mnt/nvme/tables 2001
//!   xue -d 3 -v 3016          # verbose: one "#k: move from ..." line per move
//!   xue --endgame-scylla ...  # endgame tables read from ScyllaDB (SCYLLA_HOSTS, ...)
//!   xue --tables-scylla ...   # macroxue's tables too: nothing local but the binary

use g2048_worker::endgame::{squeeze, Squeezer, Table};
use g2048_worker::endgame_db::EndgameDb;
use g2048_worker::xue::{Cache, Game, Source, Tables, Tuple, MOVE_NAMES, T10, T11};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::Instant;

fn main() {
    let mut depth = 3;
    let mut games = 1u32;
    let mut threads = std::thread::available_parallelism().unwrap().get();
    let mut tables = ".".to_string();
    let mut verbose = false;
    let mut seed = 1u32;
    let mut save_threshold = 0.1;
    let mut dump_phase = 0i32;
    // Solved endgame tables (directories with a `table` file), consulted before macroxue.
    let mut endgame_dirs: Vec<String> = Vec::new();
    // Also every complete endgame table loaded into ScyllaDB (src/endgame_db.rs).
    let mut endgame_scylla = false;
    // macroxue's tables from ScyllaDB (chunks fetched on first use) instead of --tables.
    let mut tables_scylla = false;
    // --network FILE: an n-tuple network (train) plays 2-ply until the first tile of rank
    // --network-until (14 = 16384), then the usual player takes over.
    let mut network: Option<String> = None;
    let mut network_until = 14i32;
    // --stop-rank R: end each game once it holds a tile of rank R (e.g. 14 = 16384).
    let mut stop_rank = 0i32;
    // --dump-search: log every decision the main search makes ("SEARCH seed move cells... m").
    let mut dump_search = false;
    // --policy FILE [--policy-p P]: after the network phase, a policy network imitating the
    // search plays any move the tables don't, when it is at least P sure (default 0.88).
    let mut policy_file: Option<String> = None;
    let mut policy_p = 0.88f32;
    // --chain DIR (repeatable): chain tables (endgame::ChainTable) play where the search would.
    let mut chain_dirs: Vec<String> = Vec::new();
    // --chain-max-p P: use a chain table's move only when its best success probability is at
    // most P (below that the table sees real risk; near 1 every move looks the same to it).
    let mut chain_max_p = 2.0f32;
    // --chain-tie D: among the moves a chain table rates within 0.001 of its best, pick by
    // macroxue's search at depth D (0 = the table's first best move).
    let mut chain_tie = 0i32;
    // Online exact solving of squeezed builds: max free cells (0 = off), max fixed-tile rank,
    // min target rank.
    let (mut squeeze_free, mut squeeze_min_big, mut squeeze_big, mut squeeze_target) = (0usize, 7u8, 9u8, 11u8);
    // Log squeezes ("SQZ seed move big target cells", once per new squeeze) and tile creations
    // ("MADE seed move rank" for 2048 and up) with at most this many free cells (0 = off).
    let mut log_squeeze = 0usize;
    let mut deep: Option<(i32, usize, i32, i32)> = None;
    // End games once they hold every tile from 32768 down to 2^stop_at (0 = play out).
    let mut stop_at = 0i32;
    let mut starts: Vec<(u32, Vec<i32>)> = Vec::new();
    let mut depth_after: Option<(i32, i32)> = None;
    let mut stop_win = false;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || {
            i += 1;
            args[i].clone()
        };
        match a {
            "-d" => depth = val().parse().unwrap(),
            "-i" => games = val().parse().unwrap(),
            "-s" => save_threshold = val().parse().unwrap(),
            "--threads" => threads = val().parse().unwrap(),
            "--tables" => tables = val(),
            "--dump-phase" => dump_phase = val().parse().unwrap(),
            "--endgame" => endgame_dirs.push(val()),
            "--endgame-scylla" => endgame_scylla = true,
            "--tables-scylla" => tables_scylla = true,
            "--network" => network = Some(val()),
            "--network-until" => network_until = val().parse().unwrap(),
            "--stop-rank" => stop_rank = val().parse().unwrap(),
            "--dump-search" => dump_search = true,
            "--policy" => policy_file = Some(val()),
            "--policy-p" => policy_p = val().parse().unwrap(),
            "--chain" => chain_dirs.push(val()),
            "--chain-max-p" => chain_max_p = val().parse().unwrap(),
            "--chain-tie" => chain_tie = val().parse().unwrap(),
            "--squeeze" => squeeze_free = val().parse().unwrap(),
            "--log-squeeze" => log_squeeze = val().parse().unwrap(),
            // --deep D,E,R[,RMAX]: search at depth D instead when at most E cells are empty and
            // the largest tile is 2^R .. 2^RMAX (RMAX defaults to 17).
            "--deep" => {
                let v: Vec<i32> = val().split(',').map(|x| x.parse().unwrap()).collect();
                deep = Some((v[0], v[1] as usize, v[2], *v.get(3).unwrap_or(&17)));
            }
            "--stop-at" => stop_at = val().parse().unwrap(),
            // --stop-win: end each game as soon as it has a 65536 (for rate measurements).
            "--stop-win" => stop_win = true,
            // --depth-after L,D: once the board holds every tile 32768..2^L, search at depth D
            // (after the table phase the shallow search plays the merge cascade better).
            "--depth-after" => {
                let v: Vec<i32> = val().split(',').map(|x| x.parse().unwrap()).collect();
                depth_after = Some((v[0], v[1]));
            }
            // --start FILE: play from boards in "PHASE<k> seed move <16 cells>" lines (game k
            // of the run starts from line k % lines, with its own seed) instead of new games.
            "--start" => {
                starts = std::fs::read_to_string(val())
                    .unwrap()
                    .lines()
                    .filter(|l| l.starts_with("PHASE") || l.starts_with("PRE"))
                    .map(|l| {
                        let f: Vec<&str> = l.split_whitespace().collect();
                        let cells: Vec<i32> = f[3..19].iter().map(|x| x.parse().unwrap()).collect();
                        (f[1].parse::<u32>().unwrap(), cells)
                    })
                    .collect();
            }
            "--squeeze-big" => squeeze_big = val().parse().unwrap(),
            "--squeeze-min-big" => squeeze_min_big = val().parse().unwrap(),
            "--squeeze-target" => squeeze_target = val().parse().unwrap(),
            "-v" => verbose = true,
            _ if a.starts_with("-d") => depth = a[2..].parse().unwrap(),
            _ if a.starts_with("-i") => games = a[2..].parse().unwrap(),
            _ => seed = a.parse().expect("seed"),
        }
        i += 1;
    }

    let t0 = Instant::now();
    // The ScyllaDB driver is async; game threads wait on their lookups with block_on.
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let db = (endgame_scylla || tables_scylla).then(|| rt.block_on(EndgameDb::connect()).expect("ScyllaDB"));
    let t = match &db {
        Some(d) if tables_scylla => {
            let src = |f| rt.block_on(d.tuple_source(f, rt.handle().clone())).unwrap_or_else(|e| panic!("{e:#}"));
            Tables { t11: Tuple::remote(src(Tuple::<T11>::file()), true), t10: Tuple::remote(src(Tuple::<T10>::file()), true) }
        }
        _ => Tables { t11: Tuple::open(&tables), t10: Tuple::open(&tables) },
    };
    let endgames: Vec<Table> = endgame_dirs
        .iter()
        .map(|d| Table::open(std::path::Path::new(d)).unwrap_or_else(|e| panic!("{d}: {e}")))
        .collect();
    let db_endgames = db.as_ref().filter(|_| endgame_scylla);
    let chains: Vec<g2048_worker::endgame::ChainTable> = chain_dirs
        .iter()
        .map(|d| g2048_worker::endgame::ChainTable::open(std::path::Path::new(d)).unwrap_or_else(|e| panic!("{d}: {e}")))
        .collect();
    let pol = policy_file.as_ref().map(|p| g2048_worker::imitation::Policy::load(p).unwrap_or_else(|e| panic!("{e}")));
    let net = network.as_ref().map(|p| g2048_worker::ntuple_db::LocalNet::open(p).unwrap_or_else(|e| panic!("{e:#}")));
    let db_tables = db_endgames.map_or(0, |d| d.tables.len());
    eprintln!(
        "tables ready in {:.1}s ({} endgame tables, {db_tables} in ScyllaDB)",
        t0.elapsed().as_secs_f64(),
        endgames.len()
    );
    let table_move = |bb: u64| -> Option<(f32, i32)> {
        let local = || endgames.iter().find_map(|t| t.suggest(bb));
        // A failed read leaves the move to the search rather than guessing.
        let remote = || db_endgames.and_then(|d| rt.block_on(d.suggest(bb)).unwrap_or(None));
        local().or_else(remote).filter(|x| x.0 > 0.0).map(|(p, m)| (p, m as i32))
    };

    let next = AtomicU32::new(0);
    let totals = Mutex::new((0i64, [0u32; 20], 0u32));
    std::thread::scope(|s| {
        for _ in 0..threads.min(games as usize) {
            std::thread::Builder::new()
                .stack_size(1 << 30)
                .spawn_scoped(s, || {
                    let mut cache = Cache::new();
                    let mut squeezer = Squeezer::new(squeeze_free, squeeze_min_big, squeeze_big, squeeze_target);
                    let mut deep_cache = deep.map(|_| Cache::new());
                    let mut after_cache = depth_after.map(|_| Cache::new());
                    let mut tie_cache = (chain_tie > 0).then(Cache::new);
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= games {
                            break;
                        }
                        let game_seed = seed + k;
                        let mut g = Game::new(game_seed);
                        if !starts.is_empty() {
                            let (orig, cells) = &starts[k as usize % starts.len()];
                            for i in 0..16 {
                                g.board.b[i % 4][i / 4] = cells[i];
                            }
                            // Label the game by its start (seed of the original game).
                            let _ = orig;
                        }
                        let start = Instant::now();
                        let mut log = String::new();
                        // Levels already dumped: level k = first board holding every tile
                        // from 32768 down to 2^k ("PHASE<k> seed move cells...").
                        let mut dumped = [false; 16];
                        let mut squeezed = 0u64;
                        let mut deepened = 0u64;
                        let mut after_on = false;
                        // Handed over from the network (latched at the first tile of rank network_until).
                        let mut handed = net.is_none();
                        let mut net_moves = 0u64;
                        let mut policy_moves = 0u64;
                        let mut chain_moves = 0u64;
                        let mut last_sqz: Option<(u64, u8, u8)> = None;
                        let mut made = [0u8; 16];
                        let first = |b: &g2048_worker::xue::Board| -> Option<(f32, i32)> {
                            if (stop_win && b.max_rank() >= 16) || (stop_rank > 0 && b.max_rank() >= stop_rank) {
                                return Some((0.0, -1));
                            }
                            handed |= b.max_rank() >= network_until;
                            if !handed {
                                let gb: g2048_worker::game::Board = std::array::from_fn(|i| b.b[i % 4][i / 4] as u8);
                                // game::MOVES (up, down, left, right) -> ours (up, left, right, down).
                                if let Some((m, v)) = net.as_ref().unwrap().best_move(&gb) {
                                    net_moves += 1;
                                    return Some((v, [0, 3, 1, 2][m]));
                                }
                            }
                            let bb = b.bitboard()?;
                            if let Some((lvl, _)) = depth_after {
                                // Latch before the table answers: its success merges the
                                // level's tiles away.
                                let mut have = [false; 16];
                                for i in 0..16 {
                                    have[((bb >> (4 * i)) & 15) as usize] = true;
                                }
                                after_on |= (lvl as usize..16).all(|r| have[r]);
                            }
                            if let Some(x) = table_move(bb) {
                                return Some(x);
                            }
                            // Chain tables and the policy stand in for the main search only: not
                            // in the cascade after L11, and not where macroxue's lookup tables apply.
                            if (!chains.is_empty() || pol.is_some()) && !after_on {
                                let (mut m1, mut m2) = (0i32, 0i32);
                                let p = g2048_worker::xue::params();
                                let lookup = t.t11.suggest(b, &mut m1) > p.t11 || t.t10.suggest(b, &mut m2) > p.t10;
                                if !lookup {
                                    if let Some(vals) = chains.iter().find_map(|c| c.move_values(bb, 6)) {
                                        let best = vals.iter().map(|v| v.0).fold(0f32, f32::max);
                                        if best > 0.0 && best <= chain_max_p {
                                            let near: Vec<usize> = vals.iter().filter(|v| v.0 >= best - 0.001).map(|v| v.1).collect();
                                            let m = match (near.len(), tie_cache.as_mut()) {
                                                (1, _) | (_, None) => near[0],
                                                (_, Some(tc)) => {
                                                    // Shallow search scores every root move; keep the best near-tied one.
                                                    let mut mm = 0i32;
                                                    let _ = g2048_worker::xue::search_fast(b, chain_tie, tc, &mut mm);
                                                    let sc = g2048_worker::xue::last_root_scores();
                                                    *near.iter().max_by_key(|&&m| sc[m]).unwrap()
                                                }
                                            };
                                            chain_moves += 1;
                                            return Some((best, m as i32));
                                        }
                                    }
                                }
                            }
                            if let (Some(pol), false) = (pol.as_ref(), after_on) {
                                let (mut m1, mut m2) = (0i32, 0i32);
                                let p = g2048_worker::xue::params();
                                let lookup = t.t11.suggest(b, &mut m1) > p.t11 || t.t10.suggest(b, &mut m2) > p.t10;
                                if !lookup {
                                    let legal: [bool; 4] = std::array::from_fn(|m| {
                                        let mut c = *b;
                                        c.do_move(m)
                                    });
                                    let pr = pol.move_probs(bb, &legal);
                                    let best = (0..4).filter(|&m| legal[m]).max_by(|&a, &c| pr[a].total_cmp(&pr[c]));
                                    if let Some(m) = best.filter(|&m| pr[m] >= policy_p) {
                                        policy_moves += 1;
                                        return Some((pr[m], m as i32));
                                    }
                                }
                            }
                            if stop_at > 0 {
                                let mut have = [false; 16];
                                for i in 0..16 {
                                    have[((bb >> (4 * i)) & 15) as usize] = true;
                                }
                                if (stop_at as usize..16).all(|r| have[r]) {
                                    return Some((0.0, -1));
                                }
                            }
                            if let (Some((lvl, d)), Some(ac)) = (depth_after, after_cache.as_mut()) {
                                let _ = lvl;
                                if after_on {
                                    let mut m = 0i32;
                                    let (_, p) = g2048_worker::xue::suggest_move(&t, b, d, ac, &mut m);
                                    return Some((p, m));
                                }
                            }
                            if let (Some((d, e, r, rmax)), Some(dc)) = (deep, deep_cache.as_mut()) {
                                let empty = (0..16).filter(|i| (bb >> (4 * i)) & 15 == 0).count();
                                if empty <= e && (r..=rmax).contains(&b.max_rank()) {
                                    let mut m = 0i32;
                                    let (src, p) = g2048_worker::xue::suggest_move(&t, b, d, dc, &mut m);
                                    if src == Source::Search {
                                        deepened += 1;
                                        return Some((p, m));
                                    }
                                }
                            }
                            if squeeze_free == 0 {
                                return None;
                            }
                            let r = squeezer.suggest(bb).map(|(p, m)| (p, m as i32));
                            squeezed += r.is_some() as u64;
                            r
                        };
                        g.play(&t, depth, &mut cache, first, |g, m, src, prob| {
                            if dump_search && src == Source::Search && m >= 0 {
                                let cells: Vec<String> = (0..16).map(|i| g.board.b[i % 4][i / 4].to_string()).collect();
                                let sc: Vec<String> = g2048_worker::xue::last_root_scores().iter().map(|x| x.to_string()).collect();
                                log.push_str(&format!("SEARCH {} {} {} {m} {}\n", game_seed, g.moves, cells.join(" "), sc.join(" ")));
                            }
                            if log_squeeze > 0 {
                                if let Some(bb) = g.board.bitboard() {
                                    let mut count = [0u8; 16];
                                    for i in 0..16 {
                                        count[((bb >> (4 * i)) & 15) as usize] += 1;
                                    }
                                    for r in 11..16 {
                                        if count[r] > made[r] {
                                            log.push_str(&format!("MADE {} {} {}\n", game_seed, g.moves, r));
                                        }
                                        made[r] = count[r];
                                    }
                                    let sq = squeeze(bb, log_squeeze, squeeze_min_big, squeeze_big, squeeze_target);
                                    let key = sq.map(|(bg, t)| (g2048_worker::endgame::bigs(bb, bg), bg, t));
                                    if key.is_some() && key != last_sqz {
                                        let (bg, t) = sq.unwrap();
                                        let cells: Vec<String> = (0..16).map(|i| ((bb >> (4 * i)) & 15).to_string()).collect();
                                        log.push_str(&format!("SQZ {} {} {} {} {}\n", game_seed, g.moves, bg, t, cells.join(" ")));
                                    }
                                    last_sqz = key;
                                }
                            }
                            if dump_phase > 0 {
                                let mut have = [false; 32];
                                for r in g.board.b.iter().flatten() {
                                    have[*r as usize] = true;
                                }
                                // "PRE14": first board holding a 16384 (the build of 32768 starts).
                                if have[14] && !dumped[0] {
                                    dumped[0] = true;
                                    let cells: Vec<String> =
                                        (0..16).map(|i| g.board.b[i % 4][i / 4].to_string()).collect();
                                    log.push_str(&format!("PRE14 {} {} {}\n", game_seed, g.moves, cells.join(" ")));
                                }
                                for k in (dump_phase..=15).rev() {
                                    if !have[k as usize] {
                                        break;
                                    }
                                    if !dumped[k as usize] && (k..=15).all(|r| have[r as usize]) {
                                        dumped[k as usize] = true;
                                        let cells: Vec<String> =
                                            (0..16).map(|i| g.board.b[i % 4][i / 4].to_string()).collect();
                                        log.push_str(&format!("PHASE{k} {} {} {}\n", game_seed, g.moves, cells.join(" ")));
                                    }
                                }
                            }
                            if verbose && m >= 0 {
                                let what = match src {
                                    Source::Endgame => format!("from endgame, prob {prob:.3}"),
                                    Source::Tuple11 => format!("from lookup-11, prob {prob:.3}"),
                                    Source::Tuple10 => format!("from lookup-10, prob {prob:.3}"),
                                    Source::Search => format!("from search, h-score {:.3}", prob / 1000.0),
                                };
                                log.push_str(&format!("#{}: {:>5} {what}\n", g.moves + 1, MOVE_NAMES[m as usize]));
                            }
                        });
                        let secs = start.elapsed().as_secs_f64();
                        let mut out = log;
                        out.push_str(&g.report());
                        out.push_str(&format!(
                            "game# {} moves {} seconds {:.1} moves/s {:.1} squeezed {} solves {} states {} aborts {} deepened {} network {} policy {} chain {}\n",
                            game_seed,
                            g.moves,
                            secs,
                            g.moves as f64 / secs,
                            squeezed,
                            squeezer.solves,
                            squeezer.states,
                            squeezer.aborts,
                            deepened,
                            net_moves,
                            policy_moves,
                            chain_moves
                        ));
                        squeezer.aborts = 0;
                        squeezer.solves = 0;
                        squeezer.states = 0;
                        let mut tot = totals.lock().unwrap();
                        tot.0 += g.score();
                        tot.1[g.board.max_rank() as usize] += 1;
                        tot.2 += 1;
                        if games > 1 {
                            out.push_str(&format!("{}-game average {} max ", tot.2, tot.0 / tot.2 as i64));
                            for (r, &c) in tot.1.iter().enumerate() {
                                if c > 0 {
                                    out.push_str(&format!(
                                        "{}*{}({:.1}%) ",
                                        1u64 << r,
                                        c,
                                        100.0 * c as f64 / tot.2 as f64
                                    ));
                                }
                            }
                            out.push('\n');
                        }
                        print!("{out}");
                        drop(tot);
                    }
                })
                .unwrap();
        }
    });

    if let Some(d) = &db {
        eprintln!("ScyllaDB endgame: {}; macroxue tables: {}", d.stats.summary(), d.tuple_stats.summary());
    }
    if tables_scylla {
        return;
    }
    for r in [t.t11.save(&tables, save_threshold), t.t10.save(&tables, save_threshold)] {
        match r {
            Ok(true) => eprintln!("saved table"),
            Ok(false) => {}
            Err(e) => eprintln!("save failed: {e}"),
        }
    }
}
