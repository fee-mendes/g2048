//! How often a network (2-ply) agrees with the search's recorded decisions, by confidence.
//!
//!   agree NET.bin SEARCH_LOG      (lines "SEARCH seed move <16 row-major ranks> m", xue numbering)
//!
//! Confidence = (best - second best) / |best| of the network's 2-ply move values. Prints, for
//! the most confident X% of decisions, how often the network's pick equals the search's.

use g2048_worker::ntuple_db::LocalNet;
use rayon::prelude::*;

/// xue numbering (up, left, right, down) -> game::MOVES (up, down, left, right).
const XUE_TO_GAME: [usize; 4] = [0, 2, 3, 1];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let net = LocalNet::open(&args[0]).unwrap();
    let text = std::fs::read_to_string(&args[1]).unwrap();
    let rows: Vec<([u8; 16], usize)> = text
        .lines()
        .filter(|l| l.starts_with("SEARCH "))
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            let b: [u8; 16] = std::array::from_fn(|i| f[3 + i].parse().unwrap());
            (b, XUE_TO_GAME[f[19].parse::<usize>().unwrap()])
        })
        .collect();
    // (confidence, agrees)
    let mut res: Vec<(f32, bool)> = rows
        .par_iter()
        .filter_map(|(b, m)| {
            let mut v = net.move_values(b);
            if v.len() < 2 {
                return None; // forced move: nothing to decide
            }
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            let conf = (v[0].1 - v[1].1) / v[0].1.abs().max(1.0);
            Some((conf, v[0].0 == *m))
        })
        .collect();
    res.sort_by(|a, b| b.0.total_cmp(&a.0));
    let n = res.len();
    let all = res.iter().filter(|r| r.1).count();
    println!("{} decisions with a choice ({} forced skipped); overall agreement {:.1}%", n, rows.len() - n, 100.0 * all as f64 / n as f64);
    println!("{:>8} {:>12} {:>10}", "coverage", "confidence>=", "agreement");
    for pct in [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100] {
        let k = (n * pct / 100).max(1);
        let agree = res[..k].iter().filter(|r| r.1).count();
        println!("{:>7}% {:>12.4} {:>9.2}%", pct, res[k - 1].0, 100.0 * agree as f64 / k as f64);
    }
}
