//! N-tuple features, mirroring engine/ntuple.py: every tuple read in all 8
//! symmetries, patterns packed 4 bits per cell (exponents above 15 capped).

use crate::canonical::syms;
use crate::game::Board;

/// (tuple id, pattern): the primary key of a row in g2048.ntuple.
pub type Feature = (i8, i32);

pub fn tuples(name: &str) -> Vec<Vec<usize>> {
    match name {
        "4x4" => vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![0, 1, 4, 5], vec![5, 6, 9, 10]],
        "4x6" => vec![
            vec![0, 1, 2, 3, 4, 5],
            vec![4, 5, 6, 7, 8, 9],
            vec![0, 1, 2, 4, 5, 6],
            vec![4, 5, 6, 8, 9, 10],
        ],
        other => panic!("unknown TUPLES {other:?}"),
    }
}

pub struct Features {
    index: Vec<(i8, Vec<usize>)>,
}

impl Features {
    pub fn new(name: &str) -> Self {
        let mut index = Vec::new();
        for (t, cells) in tuples(name).iter().enumerate() {
            let mut seen: Vec<Vec<usize>> = Vec::new();
            for p in syms().perms.iter() {
                let mapped: Vec<usize> = cells.iter().map(|&i| p[i]).collect();
                if !seen.contains(&mapped) {
                    seen.push(mapped.clone());
                    index.push((t as i8, mapped));
                }
            }
        }
        Features { index }
    }

    /// (tuple id, board cells read) for every tuple x distinct symmetry, in feature order.
    pub fn cells(&self) -> &[(i8, Vec<usize>)] {
        &self.index
    }

    pub fn count(&self) -> usize {
        self.index.len()
    }

    pub fn of(&self, board: &Board) -> Vec<Feature> {
        self.index
            .iter()
            .map(|(t, cells)| {
                let mut v: i32 = 0;
                for &c in cells {
                    v = (v << 4) | board[c].min(15) as i32;
                }
                (*t, v)
            })
            .collect()
    }
}
