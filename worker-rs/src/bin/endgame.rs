//! Solve final-phase boards exactly (see src/endgame.rs).
//! Reads "PHASE[k] <seed> <move> <16 row-major exponents>" lines (from `xue --dump-phase`)
//! and prints "<seed> <P*> <best move> <states> <seconds>".
//!
//!   grep PHASE games.log | endgame --big 10 [--target R] [--mode fixed|follow|free] [--out DIR] [-v]

use g2048_worker::endgame::{bigs, canonical, pack, seeds, transform, Mode, Packing, Solver};
use std::io::BufRead;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let big: u8 = args.iter().position(|a| a == "--big").map(|i| args[i + 1].parse().unwrap()).unwrap_or(10);
    let layered = !args.iter().any(|a| a == "--dfs");
    let verbose = args.iter().any(|a| a == "-v");
    // --target R: making a tile of rank R also counts as success.
    let target: u8 = args.iter().position(|a| a == "--target").map(|i| args[i + 1].parse().unwrap()).unwrap_or(0);
    let mode = match args.iter().position(|a| a == "--mode").map(|i| args[i + 1].as_str()) {
        None | Some("fixed") => Mode::Fixed,
        Some("follow") => Mode::Follow,
        Some("free") => Mode::Free,
        Some(m) => panic!("unknown mode {m}"),
    };
    // --out DIR: write each solved board's layers to DIR/<seed>/ (needed when bigger than RAM).
    let out: Option<String> = args.iter().position(|a| a == "--out").map(|i| args[i + 1].clone());
    // Table mode: --layout "<16 row-major exponents>" builds the table for that layout of big
    // tiles (canonical orientation) from every small-tile arrangement up to --budget.
    if let Some(i) = args.iter().position(|a| a == "--layout") {
        let cells: Vec<u8> = args[i + 1].split_whitespace().map(|x| x.parse().unwrap()).collect();
        let given = bigs(pack(&cells.try_into().expect("16 cells")), big);
        let layout = canonical(given);
        let t = (0..8).find(|&t| transform(t, given) == layout).unwrap();
        // --extra "cell:rank,...": seed with each of these tiles added in turn (cells in the
        // frame of --layout), e.g. the 2048's usual spots under a 32768..4096 corner.
        let extras: Vec<(usize, u64)> = args
            .iter()
            .position(|a| a == "--extra")
            .map(|i| {
                args[i + 1]
                    .split(',')
                    .map(|e| {
                        let (c, r) = e.split_once(':').unwrap();
                        (c.parse().unwrap(), r.parse().unwrap())
                    })
                    .collect()
            })
            .unwrap_or_default();
        let budget: u32 = args.iter().position(|a| a == "--budget").map(|i| args[i + 1].parse().unwrap()).unwrap_or(96);
        let dir = std::path::PathBuf::from(out.expect("--out required"));
        let mut solver = Solver::with_target(big, mode, target);
        // --compact: 6-byte keys and u16 values (big tiles never move in fixed mode).
        if args.iter().any(|a| a == "--compact") {
            assert_eq!(mode, Mode::Fixed, "--compact needs --mode fixed");
            solver.packing = Some(Packing::new(layout));
        }
        let seeds: Vec<u64> = if extras.is_empty() {
            seeds(layout, big, budget)
        } else {
            extras.iter().flat_map(|&(c, r)| seeds(transform(t, given | r << (4 * c)), big, budget)).collect()
        };
        if let Some(i) = args.iter().position(|a| a == "--max-sum") {
            solver.max_sum = args[i + 1].parse().unwrap();
        }
        eprintln!("layout {layout:016x}: {} seeds", seeds.len());
        let t = Instant::now();
        let layers = solver.solve_seeds(&seeds, Some(&dir), verbose);
        let mode_name = format!("{mode:?}").to_lowercase();
        std::fs::write(dir.join("table"), format!("{layout:016x} {big} {mode_name} {target}\n")).unwrap();
        println!("{layout:016x} states {} ({:.0}s)", layers.states(), t.elapsed().as_secs_f64());
        return;
    }
    let run = move || {
        let mut solver = Solver::with_target(big, mode, target);
        for line in std::io::stdin().lock().lines() {
            let line = line.unwrap();
            let f: Vec<&str> = line.split_whitespace().collect();
            if !f.first().is_some_and(|t| t.starts_with("PHASE")) || f.len() != 19 {
                continue;
            }
            let cells: [u8; 16] = std::array::from_fn(|i| f[3 + i].parse().unwrap());
            let t = Instant::now();
            let b = pack(&cells);
            // Squeeze samples carry "seed:move:big:target:success" in the seed field.
            let tag: Vec<&str> = f[1].split(':').collect();
            if tag.len() == 5 {
                let (bg, tg): (u8, u8) = (tag[2].parse().unwrap(), tag[3].parse().unwrap());
                let mut s = Solver::build_to(bg, tg);
                s.max_sum = g2048_worker::endgame::tile_sum(b) + (1 << bg) + 64;
                let layers = s.solve_layers(b, None, verbose);
                let (p, m) = s.best_from(&layers, b);
                println!("{} big {bg} target {tg} P* {:.4} move {m} actual {} states {} {:.1}s", f[1], p, tag[4], layers.states(), t.elapsed().as_secs_f64());
                use std::io::Write as _;
                std::io::stdout().flush().unwrap();
                continue;
            }
            // --max-sum S: states with a larger tile sum count as lost (a lower bound on P*).
            if let Some(i) = args.iter().position(|a| a == "--max-sum") {
                solver.max_sum = args[i + 1].parse().unwrap();
            }
            // --compact: big tiles never move in fixed mode, so store only the free cells.
            if args.iter().any(|a| a == "--compact") {
                assert_eq!(mode, Mode::Fixed, "--compact needs --mode fixed");
                solver.packing = Some(Packing::new(bigs(b, big)));
            }
            let (p, m, n) = if layered {
                let dir = out.as_ref().map(|o| std::path::Path::new(o).join(f[1]));
                let layers = solver.solve_layers(b, dir.as_deref(), verbose);
                let (p, m) = solver.best_from(&layers, b);
                (p, m, layers.states())
            } else {
                solver.memo.clear();
                let (p, m) = solver.best(b);
                (p, m, solver.memo.len())
            };
            println!("{} {:.4} {} {} {:.1}", f[1], p, m, n, t.elapsed().as_secs_f64());
        }
    };
    std::thread::Builder::new().stack_size(1 << 30).spawn(run).unwrap().join().unwrap();
}
