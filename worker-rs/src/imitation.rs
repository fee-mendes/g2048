//! A policy n-tuple network imitating the search (see src/bin/policy.rs): each of the 4
//! six-cell tuples (4x6) is read on all 8 symmetries of the board; a pattern holds one
//! logit per move in its own frame; P(move) = softmax over legal moves of the summed
//! logits. Moves use xue numbering (up, left, right, down); boards are row-major bitboards.

use crate::endgame::{sym_move, transform};
use crate::ntuple::tuples;

/// One training example: the search's decision on a board.
pub struct Sample {
    pub board: u64,
    pub best: usize,
    pub legal: [bool; 4],
    pub target: [f32; 4],
}

pub struct Policy {
    cells: Vec<Vec<usize>>,
    size: usize,
    w: Vec<f32>,
}

impl Policy {
    pub fn new() -> Self {
        let cells = tuples("4x6");
        let size = 1usize << (4 * cells[0].len());
        Policy { w: vec![0.0; cells.len() * size * 4], cells, size }
    }

    /// (weight base index, move in the tuple's frame for each of our moves) for all 32 features.
    pub fn features(&self, b: u64) -> Vec<(usize, [usize; 4])> {
        let mut out = Vec::with_capacity(32);
        for t in 0..8 {
            let c = transform(t, b);
            let map = [sym_move(t, 0), sym_move(t, 1), sym_move(t, 2), sym_move(t, 3)];
            for (k, cells) in self.cells.iter().enumerate() {
                let p = cells.iter().fold(0usize, |p, &i| (p << 4) | ((c >> (4 * i)) & 15) as usize);
                out.push(((k * self.size + p) * 4, map));
            }
        }
        out
    }

    pub fn probs(&self, feats: &[(usize, [usize; 4])], legal: &[bool; 4]) -> [f32; 4] {
        let mut z = [0f32; 4];
        for &(base, map) in feats {
            for m in 0..4 {
                z[m] += self.w[base + map[m]];
            }
        }
        let mx = (0..4).filter(|&m| legal[m]).map(|m| z[m]).fold(f32::NEG_INFINITY, f32::max);
        let mut p = [0f32; 4];
        let mut sum = 0.0;
        for m in 0..4 {
            if legal[m] {
                p[m] = (z[m] - mx).exp();
                sum += p[m];
            }
        }
        p.map(|x| x / sum)
    }

    /// Move probabilities for bitboard `b` given which moves are legal (xue numbering).
    pub fn move_probs(&self, b: u64, legal: &[bool; 4]) -> [f32; 4] {
        self.probs(&self.features(b), legal)
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let bytes: Vec<u8> = self.w.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(path, bytes)
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let mut p = Policy::new();
        let raw = std::fs::read(path)?;
        if raw.len() != p.w.len() * 4 {
            return Err(std::io::Error::other(format!("{path}: {} bytes, expected {}", raw.len(), p.w.len() * 4)));
        }
        p.w = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(p)
    }

    pub fn update(&mut self, s: &Sample, lr: f32) {
        let feats = self.features(s.board);
        let p = self.probs(&feats, &s.legal);
        let step = lr / feats.len() as f32;
        for &(base, map) in &feats {
            for m in 0..4 {
                if s.legal[m] {
                    self.w[base + map[m]] += step * (s.target[m] - p[m]);
                }
            }
        }
    }
}

