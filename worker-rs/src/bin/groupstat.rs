//! How many weight rows a network move needs if each row holds every weight sharing the
//! values of some cells of the tuple (the "key cells"), over moves of real network games.
//! For each tuple, every choice of 2-4 key cells is tried.
use g2048_worker::game::Game;
use g2048_worker::ntuple_db::LocalNet;
use std::collections::HashSet;
fn main() {
    let net = LocalNet::open(&std::env::args().nth(1).unwrap()).unwrap();
    // Wanted features of sampled moves (every 5th move of 4 games, up to 16384).
    let mut moves: Vec<Vec<(i8, i32)>> = Vec::new();
    for seed in 0..4 {
        let mut g = Game::new(424242 + seed);
        let mut k = 0;
        while let Some((m, _)) = net.best_move(&g.board) {
            if g.max_tile() >= 16384 { break; }
            if k % 5 == 0 { moves.push(net.wanted(&g.board)); }
            k += 1;
            g.play(m);
        }
    }
    let n = moves.len() as f64;
    // Cell i of a 6-cell pattern is bits 4*(5-i)..: the first cell is the most significant.
    let key = |p: i32, mask: u32| -> i32 { (0..6).filter(|i| mask >> i & 1 == 1).fold(0, |k, i| (k << 4) | ((p >> (4 * (5 - i))) & 15)) };
    let mut best_by_size = [0f64; 7];
    let mut best_total = 0.0;
    for t in 0..4i8 {
        let mut res: Vec<(f64, u32)> = (0u32..64)
            .filter(|m| (2..=4).contains(&m.count_ones()))
            .map(|mask| {
                let rows: usize = moves
                    .iter()
                    .map(|w| w.iter().filter(|f| f.0 == t).map(|&(_, p)| key(p, mask)).collect::<HashSet<_>>().len())
                    .sum();
                (rows as f64 / n, mask)
            })
            .collect();
        res.sort_by(|a, b| a.0.total_cmp(&b.0));
        let per_tuple_now: f64 = moves.iter().map(|w| w.iter().filter(|f| f.0 == t).count()).sum::<usize>() as f64 / n;
        println!("tuple {t}: {:.0} weights per move; best key cells:", per_tuple_now);
        for (rows, mask) in res.iter().take(3) {
            let cells: Vec<usize> = (0..6).filter(|i| mask >> i & 1 == 1).collect();
            println!("   cells {:?} as key ({} weights per row): {:.1} rows per move", cells, 1u64 << (4 * (6 - mask.count_ones())), rows);
        }
        best_total += res[0].0;
        for k in 2..=4u32 {
            best_by_size[k as usize] += res.iter().find(|r| r.1.count_ones() == k).unwrap().0;
        }
    }
    // 64 weights per row: one full cell (4 bits) plus 2 bits of another inside the row.
    let mut best64 = 0f64;
    for t in 0..4i8 {
        let mut best = f64::MAX;
        for c1 in 0..6 {
            for c2 in (0..6).filter(|&c| c != c1) {
                for hi in [false, true] {
                    // In-row bit mask over the 24-bit pattern.
                    let b1 = 15i32 << (4 * (5 - c1));
                    let b2 = (if hi { 12i32 } else { 3 }) << (4 * (5 - c2));
                    let keep = !(b1 | b2) & 0xff_ffff;
                    let rows: usize = moves
                        .iter()
                        .map(|w| w.iter().filter(|f| f.0 == t).map(|&(_, p)| p & keep).collect::<HashSet<_>>().len())
                        .sum();
                    best = best.min(rows as f64 / n);
                }
            }
        }
        best64 += best;
    }
    println!("rows of 64 weights (0.25 KB): {:.1} rows per move, {:.0} KB read per move", best64, best64 * 0.25);
    for k in 2..=4usize {
        let w = 1u64 << (4 * (6 - k));
        println!("{k} key cells: rows of {w} weights ({} KB): {:.1} rows per move, {:.0} KB read per move", 4 * w / 1024, best_by_size[k], best_by_size[k] * (4 * w) as f64 / 1024.0);
    }
    println!("best per tuple, total: {best_total:.1} rows per move ({} moves sampled)", moves.len());
}
