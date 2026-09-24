//! k-ply expectimax over the learned weights, mirroring scripts/search_bench.py::chance:
//! expectation(after, d) = V(after) when d = 0, else the average over tile spawns (every
//! empty cell x {2: 0.9, 4: 0.1}) of the best reply's gain' + expectation(after', d - 1);
//! a spawn with no legal reply counts 0. A move's search value is gain + expectation(after, depth - 1).
//!
//! The worker first collects every horizon afterstate (`leaves`), fetches the weights of all
//! their patterns in one go (cache / ScyllaDB), then evaluates with `expectation`.

use crate::game::{slide, Board};
use std::collections::{HashMap, HashSet};

/// Every afterstate at the search horizon below `after` (`d` more of our moves).
pub fn leaves(after: &Board, d: u32, out: &mut HashSet<Board>) {
    if d == 0 {
        out.insert(*after);
        return;
    }
    let mut b = *after;
    for i in 0..16 {
        if after[i] != 0 {
            continue;
        }
        for e in [1u8, 2u8] {
            b[i] = e;
            for m in 0..4 {
                let (nx, _) = slide(&b, m);
                if nx != b {
                    leaves(&nx, d - 1, out);
                }
            }
        }
        b[i] = 0;
    }
}

/// Expected value of `after` with `d` more of our moves; `v` = V(board) at the horizon.
pub fn expectation(after: &Board, d: u32, v: &mut impl FnMut(&Board) -> f64) -> f64 {
    if d == 0 {
        return v(after);
    }
    let empty: Vec<usize> = (0..16).filter(|&i| after[i] == 0).collect();
    if empty.is_empty() {
        return 0.0;
    }
    let mut b = *after;
    let mut total = 0.0;
    for &i in &empty {
        for (e, p) in [(1u8, 0.9), (2u8, 0.1)] {
            b[i] = e;
            let mut best = f64::NEG_INFINITY;
            for m in 0..4 {
                let (nx, g) = slide(&b, m);
                if nx != b {
                    best = best.max(g as f64 + expectation(&nx, d - 1, v));
                }
            }
            total += p * if best.is_finite() { best } else { 0.0 };
        }
        b[i] = 0;
    }
    total / empty.len() as f64
}

/// V memoized per board (horizon boards repeat a lot across branches).
pub struct Memo<'a, F: FnMut(&Board) -> f64> {
    pub f: F,
    pub seen: HashMap<Board, f64>,
    _p: std::marker::PhantomData<&'a ()>,
}

impl<'a, F: FnMut(&Board) -> f64> Memo<'a, F> {
    pub fn new(f: F) -> Self {
        Memo { f, seen: HashMap::new(), _p: std::marker::PhantomData }
    }

    pub fn get(&mut self, b: &Board) -> f64 {
        if let Some(v) = self.seen.get(b) {
            return *v;
        }
        let v = (self.f)(b);
        self.seen.insert(*b, v);
        v
    }
}
