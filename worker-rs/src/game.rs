//! 2048 rules, mirroring engine/game2048.py.
//!
//! A board is 16 cells in row-major order holding log2 exponents:
//! 0 = empty, 1 = tile 2, 2 = tile 4, ... 11 = tile 2048.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::sync::OnceLock;

pub type Board = [u8; 16];

pub const MOVES: [char; 4] = ['U', 'D', 'L', 'R'];

/// Cell indices of each line, ordered in the direction the tiles slide towards (per move in MOVES).
const LINES: [[[usize; 4]; 4]; 4] = [
    // U: columns, top to bottom
    [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]],
    // D: columns, bottom to top
    [[12, 8, 4, 0], [13, 9, 5, 1], [14, 10, 6, 2], [15, 11, 7, 3]],
    // L: rows, left to right
    [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
    // R: rows, right to left
    [[3, 2, 1, 0], [7, 6, 5, 4], [11, 10, 9, 8], [15, 14, 13, 12]],
];

/// Slide one line towards index 0. Returns (new_line, score_gain).
fn slide_line(line: [u8; 4]) -> ([u8; 4], u32) {
    let mut tiles = [0u8; 4];
    let mut n = 0;
    for &e in &line {
        if e != 0 {
            tiles[n] = e;
            n += 1;
        }
    }
    let mut out = [0u8; 4];
    let (mut gain, mut i, mut j) = (0u32, 0, 0);
    while i < n {
        if i + 1 < n && tiles[i] == tiles[i + 1] {
            let e = tiles[i] + 1;
            out[j] = e;
            gain += 1 << e;
            i += 2;
        } else {
            out[j] = tiles[i];
            i += 1;
        }
        j += 1;
    }
    (out, gain)
}

/// Every line with exponents <= 15, precomputed (65536 entries).
fn table() -> &'static [([u8; 4], u32)] {
    static TABLE: OnceLock<Vec<([u8; 4], u32)>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0u32..1 << 16)
            .map(|n| {
                slide_line([(n >> 12) as u8 & 15, (n >> 8) as u8 & 15, (n >> 4) as u8 & 15, n as u8 & 15])
            })
            .collect()
    })
}

/// Apply move `m` (index into MOVES) without spawning. Returns (new_board, score_gain).
pub fn slide(board: &Board, m: usize) -> (Board, u32) {
    let t = table();
    let mut new = *board;
    let mut gain = 0;
    for idx in &LINES[m] {
        let line = [board[idx[0]], board[idx[1]], board[idx[2]], board[idx[3]]];
        let (out, g) = if line.iter().all(|&e| e < 16) {
            let k = (line[0] as usize) << 12 | (line[1] as usize) << 8 | (line[2] as usize) << 4 | line[3] as usize;
            t[k]
        } else {
            slide_line(line)
        };
        gain += g;
        for (c, &e) in idx.iter().zip(out.iter()) {
            new[*c] = e;
        }
    }
    (new, gain)
}

pub fn legal_moves(board: &Board) -> Vec<usize> {
    (0..4).filter(|&m| slide(board, m).0 != *board).collect()
}

pub struct Game {
    pub board: Board,
    pub score: u64,
    pub turns: u32,
    rng: SmallRng,
}

impl Game {
    pub fn new(seed: u64) -> Self {
        let mut g = Game { board: [0; 16], score: 0, turns: 0, rng: SmallRng::seed_from_u64(seed) };
        g.spawn();
        g.spawn();
        g
    }

    /// Place a 2 (90%) or 4 (10%) on a random empty cell.
    pub fn spawn(&mut self) {
        let empty: Vec<usize> = (0..16).filter(|&i| self.board[i] == 0).collect();
        if !empty.is_empty() {
            let i = empty[self.rng.gen_range(0..empty.len())];
            self.board[i] = if self.rng.gen::<f64>() < 0.9 { 1 } else { 2 };
        }
    }

    /// Slide, and spawn a tile if anything moved. Returns (score_gain, moved).
    pub fn play(&mut self, m: usize) -> (u32, bool) {
        let (new, gain) = slide(&self.board, m);
        if new == self.board {
            return (0, false);
        }
        self.board = new;
        self.score += gain as u64;
        self.turns += 1;
        self.spawn();
        (gain, true)
    }

    pub fn max_tile(&self) -> u64 {
        let e = *self.board.iter().max().unwrap();
        if e == 0 { 0 } else { 1 << e }
    }

    /// The board as 4 rows of real tile values (0 = empty).
    pub fn tile_values(&self) -> Vec<Vec<u64>> {
        (0..4)
            .map(|r| (0..4).map(|c| { let e = self.board[r * 4 + c]; if e == 0 { 0 } else { 1u64 << e } }).collect())
            .collect()
    }
}
