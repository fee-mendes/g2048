//! A policy n-tuple network imitating the search, trained the way players would train it
//! online: one update after each recorded search decision, in order.
//!
//!   policy SEARCH_LOG [--epochs 3] [--lr 0.05] [--tau 0] [--out FILE]
//!
//! SEARCH_LOG lines: "SEARCH seed move <16 row-major ranks> m s_up s_left s_right s_down"
//! (xue move numbering; scores i32::MIN = illegal). Each of the 4 six-cell tuples (4x6) is
//! read on all 8 symmetries of the board; a pattern holds one logit per move, in its own
//! frame. P(move) = softmax over legal moves of the summed logits. Target: the search's
//! move, or with --tau > 0, softmax((score - best) / (tau * |best|)) over legal moves.
//! Games with seed % 10 == 0 are held out. Serving cost: 32 rows (4 logits each) per move.

use g2048_worker::imitation::{Policy, Sample};
use rayon::prelude::*;

fn arg(args: &[String], name: &str, default: &str) -> String {
    args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.to_string())
}

fn report(label: &str, net: &Policy, rows: &[Sample]) {
    let mut res: Vec<(f32, bool)> = rows
        .par_iter()
        .filter(|s| s.legal.iter().filter(|&&l| l).count() > 1)
        .map(|s| {
            let p = net.probs(&net.features(s.board), &s.legal);
            let pick = (0..4).filter(|&m| s.legal[m]).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
            (p[pick], pick == s.best)
        })
        .collect();
    res.sort_by(|a, b| b.0.total_cmp(&a.0));
    let n = res.len();
    let at = |pct: usize| {
        let k = (n * pct / 100).max(1);
        (100.0 * res[..k].iter().filter(|r| r.1).count() as f64 / k as f64, res[k - 1].0)
    };
    let cells: Vec<String> = [10, 20, 30, 50, 70]
        .iter()
        .map(|&c| {
            let (a, p) = at(c);
            format!("{c}%: {a:.1}% (p>={p:.3})")
        })
        .collect();
    println!("{label}: agreement {:.1}% | most confident {}", at(100).0, cells.join("  "));
    for thr in [0.90f32, 0.95, 0.99] {
        let sure: Vec<&(f32, bool)> = res.iter().filter(|r| r.0 >= thr).collect();
        let agree = sure.iter().filter(|r| r.1).count();
        println!(
            "    p>={thr}: {:.2}% of decisions, agreement {:.2}% ({} of {})",
            100.0 * sure.len() as f64 / n as f64,
            100.0 * agree as f64 / sure.len().max(1) as f64,
            agree,
            sure.len()
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let epochs: usize = arg(&args, "--epochs", "3").parse().unwrap();
    let lr: f32 = arg(&args, "--lr", "0.05").parse().unwrap();
    let tau: f64 = arg(&args, "--tau", "0").parse().unwrap();
    // --max-games N: train on the first N training games only (to see how gains grow with data).
    let max_games: usize = arg(&args, "--max-games", "0").parse().unwrap();
    let mut seen_games: Vec<u64> = Vec::new();
    let (mut train, mut test) = (Vec::new(), Vec::new());
    for l in std::fs::read_to_string(&args[0]).unwrap().lines().filter(|l| l.starts_with("SEARCH ")) {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() < 24 {
            continue;
        }
        let seed: u64 = f[1].parse().unwrap();
        let board = (0..16).fold(0u64, |b, i| b | f[3 + i].parse::<u64>().unwrap() << (4 * i));
        let best: usize = f[19].parse().unwrap();
        let sc: Vec<i64> = f[20..24].iter().map(|x| x.parse().unwrap()).collect();
        let legal: [bool; 4] = std::array::from_fn(|m| sc[m] != i32::MIN as i64);
        if !legal[best] {
            continue;
        }
        let target: [f32; 4] = if tau > 0.0 {
            let top = sc[best] as f64;
            let t = tau * top.abs().max(1.0);
            let e: Vec<f64> = (0..4).map(|m| if legal[m] { ((sc[m] as f64 - top) / t).exp() } else { 0.0 }).collect();
            let s: f64 = e.iter().sum();
            std::array::from_fn(|m| (e[m] / s) as f32)
        } else {
            std::array::from_fn(|m| (m == best) as u8 as f32)
        };
        let s = Sample { board, best, legal, target };
        if seed % 10 == 0 {
            test.push(s);
        } else {
            if !seen_games.contains(&seed) {
                seen_games.push(seed);
            }
            if max_games == 0 || seen_games.iter().position(|&g| g == seed).unwrap() < max_games {
                train.push(s);
            }
        }
    }
    println!("{} training decisions ({} games), {} held-out; lr {lr}, tau {tau}", train.len(), seen_games.len().min(if max_games == 0 { usize::MAX } else { max_games }), test.len());
    let mut net = Policy::new();
    for e in 1..=epochs {
        for s in &train {
            net.update(s, lr);
        }
        report(&format!("epoch {e} held-out"), &net, &test);
    }
    report("final training   ", &net, &train[..train.len().min(50000)]);
    let out = arg(&args, "--out", "");
    if !out.is_empty() {
        net.save(&out).unwrap();
        println!("saved {out}");
    }
}
