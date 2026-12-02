//! Simulates online imitation of the search: replays recorded search decisions in order,
//! applying the update a player would make after each search, and measures how often the
//! network's 2-ply pick agrees with the search on held-out games, and whether its
//! confidence predicts agreement.
//!
//!   imitate NET.bin SEARCH_LOG [--epochs 3] [--lr 0.5] [--margin 1000]
//!
//! Update (1-ply hinge): for each legal move a != the search's move s with
//! Q(a) + margin > Q(s), where Q = points + V(afterstate), move V(after s) up and V(after a)
//! down by lr * violation / 2, spread over their features. Games with seed % 10 == 0 are
//! held out.

use g2048_worker::game::{slide, Board};
use g2048_worker::ntuple_db::LocalNet;
use rayon::prelude::*;

const XUE_TO_GAME: [usize; 4] = [0, 2, 3, 1];

fn arg(args: &[String], name: &str, default: &str) -> String {
    args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.to_string())
}

/// (coverage%, agreement%) curve and overall agreement of the 2-ply pick on `rows`.
fn report(label: &str, net: &LocalNet, rows: &[(Board, usize)]) {
    let mut res: Vec<(f32, bool)> = rows
        .par_iter()
        .filter_map(|(b, m)| {
            let mut v = net.move_values(b);
            if v.len() < 2 {
                return None;
            }
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            Some(((v[0].1 - v[1].1) / v[0].1.abs().max(1.0), v[0].0 == *m))
        })
        .collect();
    res.sort_by(|a, b| b.0.total_cmp(&a.0));
    let n = res.len();
    let at = |pct: usize| {
        let k = (n * pct / 100).max(1);
        100.0 * res[..k].iter().filter(|r| r.1).count() as f64 / k as f64
    };
    println!(
        "{label}: agreement {:.1}% | most confident 10%: {:.1}%  20%: {:.1}%  30%: {:.1}%  50%: {:.1}%",
        at(100), at(10), at(20), at(30), at(50)
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut net = LocalNet::open(&args[0]).unwrap();
    let epochs: usize = arg(&args, "--epochs", "3").parse().unwrap();
    let lr: f32 = arg(&args, "--lr", "0.5").parse().unwrap();
    let margin: f32 = arg(&args, "--margin", "1000").parse().unwrap();
    let (mut train, mut test) = (Vec::new(), Vec::new());
    for l in std::fs::read_to_string(&args[1]).unwrap().lines().filter(|l| l.starts_with("SEARCH ")) {
        let f: Vec<&str> = l.split_whitespace().collect();
        let seed: u64 = f[1].parse().unwrap();
        let b: Board = std::array::from_fn(|i| f[3 + i].parse().unwrap());
        let row = (b, XUE_TO_GAME[f[19].parse::<usize>().unwrap()]);
        if seed % 10 == 0 { test.push(row) } else { train.push(row) }
    }
    println!("{} training decisions, {} held-out", train.len(), test.len());
    report("before       (held-out)", &net, &test);
    let nf = net.features_per_board() as f32;
    for e in 1..=epochs {
        let mut updates = 0u64;
        for (b, s) in &train {
            let q: Vec<(usize, f32, Board)> = (0..4)
                .filter_map(|m| {
                    let (a, g) = slide(b, m);
                    (a != *b).then(|| (m, g as f32 + net.value(&a), a))
                })
                .collect();
            let Some(&(_, qs, as_)) = q.iter().find(|x| x.0 == *s) else { continue };
            for &(m, qa, aa) in &q {
                let viol = qa + margin - qs;
                if m != *s && viol > 0.0 {
                    let d = lr * viol / 2.0 / nf;
                    net.add(&as_, d);
                    net.add(&aa, -d);
                    updates += 1;
                }
            }
        }
        println!("epoch {e}: {updates} updates");
        report(&format!("epoch {e}      (held-out)"), &net, &test);
    }
    report("after        (training)", &net, &train[..train.len().min(40000)]);
}
