//! The 8 symmetries of the board, mirroring engine/canonical.py (exact key mode only:
//! the Rust worker uses it to show Laya boards in canonical orientation).

use crate::game::{Board, MOVES};
use std::sync::OnceLock;

fn rot(r: i32, c: i32) -> (i32, i32) {
    (c, 3 - r) // 90 degrees clockwise
}

fn apply(flip: bool, k: usize, mut r: i32, mut c: i32) -> (i32, i32) {
    if flip {
        c = 3 - c;
    }
    for _ in 0..k {
        (r, c) = rot(r, c);
    }
    (r, c)
}

pub struct Symmetries {
    /// perms[s][i] = index in the original board of the cell that lands at position i.
    pub perms: [[usize; 16]; 8],
    /// move_map[s][real move] = canonical move (indices into MOVES).
    pub move_map: [[usize; 4]; 8],
    pub inv_move_map: [[usize; 4]; 8],
}

pub fn syms() -> &'static Symmetries {
    static S: OnceLock<Symmetries> = OnceLock::new();
    S.get_or_init(|| {
        let mut perms = [[0usize; 16]; 8];
        let mut move_map = [[0usize; 4]; 8];
        let mut inv = [[0usize; 4]; 8];
        let dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]; // U D L R
        for s in 0..8 {
            let (flip, k) = (s >= 4, s % 4);
            for r in 0..4 {
                for c in 0..4 {
                    let (nr, nc) = apply(flip, k, r, c);
                    perms[s][(nr * 4 + nc) as usize] = (r * 4 + c) as usize;
                }
            }
            for (m, (dr, dc)) in dirs.iter().enumerate() {
                let a = apply(flip, k, 1, 1);
                let b = apply(flip, k, 1 + dr, 1 + dc);
                let d = (b.0 - a.0, b.1 - a.1);
                let cm = dirs.iter().position(|x| *x == d).unwrap();
                move_map[s][m] = cm;
                inv[s][cm] = m;
            }
        }
        Symmetries { perms, move_map, inv_move_map: inv }
    })
}

pub fn transform(board: &Board, sym: usize) -> Board {
    let p = &syms().perms[sym];
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = board[p[i]];
    }
    out
}

const HEX: &[u8; 16] = b"0123456789abcdef";

/// (key, sym): the lexicographically smallest hex encoding over the 8 symmetries;
/// ties resolve to the lowest symmetry index.
pub fn canonical(board: &Board) -> (String, usize) {
    let mut best: Option<[u8; 16]> = None;
    let mut best_s = 0;
    for (s, p) in syms().perms.iter().enumerate() {
        let mut k = [0u8; 16];
        for i in 0..16 {
            k[i] = HEX[board[p[i]].min(15) as usize];
        }
        if best.map_or(true, |b| k < b) {
            best = Some(k);
            best_s = s;
        }
    }
    (String::from_utf8(best.unwrap().to_vec()).unwrap(), best_s)
}

pub fn to_canonical(m: usize, sym: usize) -> usize {
    syms().move_map[sym][m]
}

pub fn to_real(cm: usize, sym: usize) -> usize {
    syms().inv_move_map[sym][cm]
}

pub fn move_char(m: usize) -> char {
    MOVES[m]
}
