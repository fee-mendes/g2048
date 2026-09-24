//! 2-ply expectimax over the learned weights, mirroring scripts/search_bench.py (depth 2):
//! value(move) = gain + average over tile spawns (every empty cell x {2: 0.9, 4: 0.1})
//! of the best reply's (gain' + V(afterstate')), 0 when a spawn leaves no legal reply.

use crate::game::{slide, Board};
use crate::ntuple::{Feature, Features};
use std::collections::HashMap;

/// Everything one candidate move's expectation needs: per spawn, its probability
/// weight and the replies' (gain, patterns).
pub struct Expansion {
    empty: usize,
    spawns: Vec<(f64, Vec<(u32, Vec<Feature>)>)>,
}

pub fn expand(after: &Board, features: &Features) -> Expansion {
    let empty: Vec<usize> = (0..16).filter(|&i| after[i] == 0).collect();
    let mut spawns = Vec::with_capacity(empty.len() * 2);
    let mut b = *after;
    for &i in &empty {
        for (e, p) in [(1u8, 0.9), (2u8, 0.1)] {
            b[i] = e;
            let replies = (0..4)
                .filter_map(|m| {
                    let (a2, g2) = slide(&b, m);
                    (a2 != b).then(|| (g2, features.of(&a2)))
                })
                .collect();
            spawns.push((p, replies));
        }
        b[i] = 0;
    }
    Expansion { empty: empty.len(), spawns }
}

impl Expansion {
    pub fn features(&self) -> impl Iterator<Item = &Feature> {
        self.spawns.iter().flat_map(|(_, r)| r.iter().flat_map(|(_, fs)| fs.iter()))
    }

    /// Expected value of this afterstate under the current weights.
    pub fn expectation(&self, weights: &HashMap<Feature, i64>, scale: i64) -> f64 {
        if self.empty == 0 {
            return 0.0;
        }
        let total: f64 = self
            .spawns
            .iter()
            .map(|(p, replies)| {
                let best = replies
                    .iter()
                    .map(|(g, fs)| *g as f64 + crate::policy::value(fs, weights, scale))
                    .fold(f64::NEG_INFINITY, f64::max);
                p * if best.is_finite() { best } else { 0.0 }
            })
            .sum();
        total / self.empty as f64
    }
}
