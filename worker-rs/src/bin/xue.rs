//! Play games with the macroxue/2048-ai port (see src/xue.rs), many games in parallel
//! sharing one copy of the lookup tables. Output matches `2048b` (so outputs/report.sh
//! works on it): one report per game, with "game# N" identifying the seed.
//!
//!   xue -d 3 -i 1000 --threads 16 --tables /mnt/nvme/tables 2001
//!   xue -d 3 -v 3016          # verbose: one "#k: move from ..." line per move

use g2048_worker::endgame::{squeeze, Squeezer, Table};
use g2048_worker::xue::{Cache, Game, Source, Tables, Tuple, MOVE_NAMES};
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
    let t = Tables { t11: Tuple::open(&tables), t10: Tuple::open(&tables) };
    let endgames: Vec<Table> = endgame_dirs
        .iter()
        .map(|d| Table::open(std::path::Path::new(d)).unwrap_or_else(|e| panic!("{d}: {e}")))
        .collect();
    eprintln!("tables ready in {:.1}s ({} endgame tables)", t0.elapsed().as_secs_f64(), endgames.len());
    let table_move = |bb: u64| -> Option<(f32, i32)> {
        endgames.iter().find_map(|t| t.suggest(bb)).filter(|x| x.0 > 0.0).map(|(p, m)| (p, m as i32))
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
                        let mut last_sqz: Option<(u64, u8, u8)> = None;
                        let mut made = [0u8; 16];
                        let first = |b: &g2048_worker::xue::Board| -> Option<(f32, i32)> {
                            if stop_win && b.max_rank() >= 16 {
                                return Some((0.0, -1));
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
                            "game# {} moves {} seconds {:.1} moves/s {:.1} squeezed {} solves {} states {} aborts {} deepened {}\n",
                            game_seed,
                            g.moves,
                            secs,
                            g.moves as f64 / secs,
                            squeezed,
                            squeezer.solves,
                            squeezer.states,
                            squeezer.aborts,
                            deepened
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

    for r in [t.t11.save(&tables, save_threshold), t.t10.save(&tables, save_threshold)] {
        match r {
            Ok(true) => eprintln!("saved table"),
            Ok(false) => {}
            Err(e) => eprintln!("save failed: {e}"),
        }
    }
}
