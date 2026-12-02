//! Rust port of macroxue/2048-ai (GPL-3.0, https://github.com/macroxue/2048-ai):
//! expectimax search with a hand-made row/column heuristic, plus lazily computed
//! dynamic-programming lookup tables ("tuple moves") for building the next tile while
//! the large tiles stay in the top-left corner. Only the BIG_TUPLES build (`2048b`) is
//! ported. Arithmetic (float/int conversions, bitfield widths, the search cache and the
//! glibc rand() stream) matches the C++ so the same seed plays the same game; table files
//! use the C++ `Array` format, so tables are interchangeable with the original binary.
//!
//! Boards are `b[x][y]` (x = column), holding ranks: 0 = empty, 1 = tile 2, 2 = tile 4, ...

use memmap2::MmapOptions;
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicPtr, AtomicU16, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

pub const N: usize = 4;
pub type Cells = [[i32; N]; N];
pub const MOVE_NAMES: [&str; 4] = ["up", "left", "right", "down"];

// ---------------------------------------------------------------------------------------
// glibc rand(): the TYPE_3 additive feedback generator seeded by srand().

pub struct GlibcRand {
    state: [i32; 31],
    f: usize,
    r: usize,
}

impl GlibcRand {
    pub fn new(seed: u32) -> Self {
        let mut state = [0i32; 31];
        let mut word: i64 = if seed == 0 { 1 } else { seed as i32 as i64 };
        state[0] = word as i32;
        for s in state.iter_mut().skip(1) {
            let hi = word / 127773;
            let lo = word % 127773;
            word = 16807 * lo - 2836 * hi;
            if word < 0 {
                word += 2147483647;
            }
            *s = word as i32;
        }
        let mut g = GlibcRand { state, f: 3, r: 0 };
        for _ in 0..310 {
            g.next();
        }
        g
    }

    pub fn next(&mut self) -> i32 {
        let val = (self.state[self.f] as u32).wrapping_add(self.state[self.r] as u32);
        self.state[self.f] = val as i32;
        self.f += 1;
        self.r += 1;
        if self.f >= 31 {
            self.f = 0;
        } else if self.r >= 31 {
            self.r = 0;
        }
        (val >> 1) as i32
    }
}

// ---------------------------------------------------------------------------------------
// Tunable parameters (environment; the defaults are the original program's).

pub struct Params {
    /// XUE_PENALTY: weight of an increasing pair of neighbours in a line (12).
    pub penalty: i32,
    /// XUE_EQUAL: bonus multiplier for equal neighbours (1).
    pub equal: i32,
    /// XUE_MINPROB: chance branches below 2^-(depth + this) are cut (4).
    pub min_prob_offset: i32,
    /// XUE_T11 / XUE_T10: play the big / small table's move when its success probability
    /// exceeds this (0.1 / 0).
    pub t11: f32,
    pub t10: f32,
}

pub fn params() -> &'static Params {
    static P: OnceLock<Params> = OnceLock::new();
    P.get_or_init(|| {
        let get = |k: &str, d: i32| std::env::var(k).ok().map(|v| v.parse().unwrap()).unwrap_or(d);
        let getf = |k: &str, d: f32| std::env::var(k).ok().map(|v| v.parse().unwrap()).unwrap_or(d);
        Params {
            penalty: get("XUE_PENALTY", 12),
            equal: get("XUE_EQUAL", 1),
            min_prob_offset: get("XUE_MINPROB", 4),
            t11: getf("XUE_T11", 0.1),
            t10: getf("XUE_T10", 0.0),
        }
    })
}

// ---------------------------------------------------------------------------------------
// Line tables.

struct Maps {
    moves: Vec<u32>,
    /// (ascending, descending) heuristic score per 20-bit line.
    scores: Vec<(i32, i32)>,
}

fn maps() -> &'static Maps {
    static MAPS: OnceLock<Maps> = OnceLock::new();
    MAPS.get_or_init(|| {
        let mut moves = vec![0u32; 1 << 20];
        let mut scores = vec![(0i32, 0i32); 1 << 20];
        for i in 0..1usize << 20 {
            let mut line = [0i32; N];
            for (j, l) in line.iter_mut().enumerate() {
                *l = ((i >> (j * 5)) & 0x1f) as i32;
            }
            let mut new_x = N as i32 - 1;
            let mut merged = false;
            for x in (0..N as i32).rev() {
                let xu = x as usize;
                if line[xu] == 0 {
                    continue;
                }
                if !merged && new_x < N as i32 - 1 && line[xu] == line[(new_x + 1) as usize] {
                    line[(new_x + 1) as usize] += 1;
                    line[xu] = 0;
                    merged = true;
                } else if new_x == x {
                    new_x -= 1;
                } else {
                    line[new_x as usize] = line[xu];
                    line[xu] = 0;
                    new_x -= 1;
                    merged = false;
                }
            }
            moves[i] = line.iter().enumerate().map(|(j, &l)| (l as u32) << (j * 5)).sum();
        }
        let tile_score = |r: i32| r << r;
        let p = params();
        for i in 0..1usize << 20 {
            let mut line = [0i32; N];
            for (j, l) in line.iter_mut().enumerate() {
                *l = ((i >> (j * 5)) & 0x1f) as i32;
            }
            let mut score = tile_score(line[0]);
            for x in 0..N - 1 {
                let (a, b) = (tile_score(line[x]), tile_score(line[x + 1]));
                score += if a >= b { a + b } else { (a - b) * p.penalty };
                score += if a == b { a * p.equal } else { 0 };
            }
            let k = line.iter().fold(0usize, |k, &l| k * 32 + l as usize);
            scores[k].1 = score;
            scores[i].0 = score;
        }
        Maps { moves, scores }
    })
}

// ---------------------------------------------------------------------------------------
// Board.

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Board {
    pub b: Cells,
}

impl Board {
    /// Row-major 4-bit bitboard (cell y*4+x), or None if a tile is above 32768.
    pub fn bitboard(&self) -> Option<u64> {
        let mut v = 0u64;
        for y in 0..N {
            for x in 0..N {
                let r = self.b[x][y];
                if r > 15 {
                    return None;
                }
                v |= (r as u64) << (4 * (y * 4 + x));
            }
        }
        Some(v)
    }

    /// The cache-key packing (Board::compact) as a bitboard, or None above rank 15.
    pub fn bitboard_compact(&self) -> Option<u64> {
        let mut v = 0u64;
        for y in 0..N {
            for x in 0..N {
                let r = self.b[x][y];
                if r > 15 {
                    return None;
                }
                v = v * 16 + r as u64;
            }
        }
        Some(v)
    }

    /// From rows of ranks (`layout[y][x]`).
    pub fn from_rows(layout: [[i32; N]; N]) -> Self {
        let mut b = [[0; N]; N];
        for y in 0..N {
            for x in 0..N {
                b[x][y] = layout[y][x];
            }
        }
        Board { b }
    }

    #[inline]
    fn line_move(&mut self, m: usize) -> bool {
        let mm = &maps().moves;
        let mut moved = false;
        for k in 0..N {
            // Cells of line k, from the side the tiles slide towards.
            let cell = |i: usize| -> (usize, usize) {
                match m {
                    0 => (k, i),         // up
                    1 => (i, k),         // left
                    2 => (N - 1 - i, k), // right
                    _ => (k, N - 1 - i), // down
                }
            };
            let mut v = 0usize;
            for i in 0..N {
                let (x, y) = cell(i);
                v = v * 32 + self.b[x][y] as usize;
            }
            let mut c = mm[v] as usize;
            if c == v {
                continue;
            }
            moved = true;
            for i in (0..N).rev() {
                let (x, y) = cell(i);
                self.b[x][y] = (c % 32) as i32;
                c /= 32;
            }
        }
        moved
    }

    /// 0 = up, 1 = left, 2 = right, 3 = down (the C++ `moves[]` order).
    #[inline]
    pub fn do_move(&mut self, m: usize) -> bool {
        self.line_move(m)
    }

    pub fn max_rank(&self) -> i32 {
        self.b.iter().flatten().copied().max().unwrap()
    }

    #[inline]
    fn compact(&self) -> u64 {
        let mut c = 0u64;
        for y in 0..N {
            for x in 0..N {
                c = c.wrapping_mul(16).wrapping_add(self.b[x][y] as u64);
            }
        }
        c
    }

    #[inline]
    fn evaluate(&self) -> i32 {
        let s = &maps().scores;
        let mut score = 0;
        for y in 0..N {
            let v = (0..N).fold(0usize, |v, x| v * 32 + self.b[x][y] as usize);
            score += s[v].1;
        }
        for x in 0..N {
            let v = (0..N).fold(0usize, |v, y| v * 32 + self.b[x][y] as usize);
            score += s[v].1;
        }
        score
    }

    fn rotate(&mut self) {
        let mut r = [[0; N]; N];
        for x in 0..N {
            for y in 0..N {
                r[N - 1 - y][x] = self.b[x][y];
            }
        }
        self.b = r;
    }

    fn transpose(&mut self) {
        for x in 0..N {
            for y in x + 1..N {
                let t = self.b[x][y];
                self.b[x][y] = self.b[y][x];
                self.b[y][x] = t;
            }
        }
    }

    pub fn show(&self, out: &mut String, rand_xy: Option<(usize, usize)>) {
        use std::fmt::Write as _;
        let line = "---------------------------------\n";
        out.push_str(line);
        for y in 0..N {
            out.push('|');
            for x in 0..N {
                let r = self.b[x][y];
                let tile = if r > 0 { 1i64 << r } else { 0 };
                if rand_xy == Some((x, y)) {
                    let _ = write!(out, " > {} <", tile);
                } else if tile > 0 {
                    let _ = write!(out, "{:6}", tile);
                } else {
                    out.push_str("      ");
                }
                out.push_str(" |");
            }
            out.push('\n');
            out.push_str(line);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Search cache: direct mapped, 4M entries, same hash and bitfield widths as cache.h.

#[derive(Clone, Copy, Default)]
struct CacheEntry {
    board: u64,
    prob: f32,
    depth: i8,  // 4-bit signed in C++
    score: i32, // 28-bit signed in C++
}

pub struct Cache {
    entries: Vec<CacheEntry>,
}

const CACHE_BITS: u32 = 22;

impl Cache {
    pub fn new() -> Self {
        Cache { entries: vec![CacheEntry::default(); 1 << CACHE_BITS] }
    }

    pub fn clear(&mut self) {
        for e in self.entries.iter_mut() {
            e.board = 0;
        }
    }

    #[inline]
    fn index(board: u64) -> usize {
        let h = board.wrapping_add(board >> CACHE_BITS).wrapping_add(board >> (CACHE_BITS * 2));
        (h & ((1 << CACHE_BITS) - 1)) as usize
    }

    #[inline]
    fn lookup(&self, board: u64, prob: f32, depth: i32) -> Option<i32> {
        let e = &self.entries[Self::index(board)];
        if e.board == board && e.prob >= prob && e.depth as i32 >= depth {
            Some(e.score)
        } else {
            None
        }
    }

    #[inline]
    fn update(&mut self, board: u64, prob: f32, depth: i32, score: i32) {
        let e = &mut self.entries[Self::index(board)];
        e.board = board;
        e.prob = prob;
        e.depth = ((depth << 28) >> 28) as i8;
        e.score = (score << 4) >> 4;
    }
}

impl Default for Cache {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------------------
// Expectimax search (node.h).

struct Search<'a> {
    cache: &'a mut Cache,
    min_prob: f64,
    pass_score: i32,
    game_over_score: i32,
    skip_cache: bool,
}

fn tile_score(r: i32) -> i32 {
    r << r
}

impl Search<'_> {
    fn try_all_tiles(&mut self, board: &Board, depth: i32, prob: f32) -> i32 {
        let score = board.evaluate();
        if score < self.pass_score || depth < 0 || (prob as f64) < self.min_prob {
            return score;
        }
        let compact = board.compact();
        let empty = board.b.iter().flatten().filter(|&&r| r == 0).count() as i32;
        if !self.skip_cache {
            if let Some(s) = self.cache.lookup(compact, prob, depth) {
                return s;
            }
        }
        let tile2_prob = ((prob / empty as f32) as f64 * 0.9) as f32;
        let tile4_prob = ((prob / empty as f32) as f64 * 0.1) as f32;
        let mut total: i32 = 0;
        let mut b = *board;
        for y in 0..N {
            for x in 0..N {
                if b.b[x][y] != 0 {
                    continue;
                }
                b.b[x][y] = 1;
                total = (total as f64 + 0.9 * self.try_all_moves(&b, depth, tile2_prob, None) as f64) as i32;
                b.b[x][y] = 2;
                total = (total as f64 + 0.1 * self.try_all_moves(&b, depth, tile4_prob, None) as f64) as i32;
                b.b[x][y] = 0;
            }
        }
        self.cache.update(compact, prob, depth, total / empty);
        total / empty
    }

    fn try_all_moves(&mut self, board: &Board, depth: i32, prob: f32, mut best_move: Option<&mut i32>) -> i32 {
        let mut best = self.game_over_score;
        if let Some(bm) = best_move.as_deref_mut() {
            *bm = -1;
        }
        let root = best_move.is_some();
        let mut scores = [i32::MIN; 4];
        for i in 0..4 {
            let mut m = *board;
            if !m.do_move(i) {
                continue;
            }
            let score = self.try_all_tiles(&m, depth - 1, prob);
            scores[i] = score;
            if best == self.game_over_score || best < score {
                best = score;
                if let Some(bm) = best_move.as_deref_mut() {
                    *bm = i as i32;
                }
            }
        }
        if root {
            ROOT_SCORES.with(|c| c.set(scores));
        }
        best
    }
}

thread_local! {
    /// Scores of the four root moves of this thread's last search (i32::MIN = illegal).
    static ROOT_SCORES: std::cell::Cell<[i32; 4]> = const { std::cell::Cell::new([i32::MIN; 4]) };
}

/// The four root-move scores of the calling thread's last search (up, left, right, down).
pub fn last_root_scores() -> [i32; 4] {
    ROOT_SCORES.with(|c| c.get())
}

/// Node::Search (BIG_TUPLES build, tuple moves enabled). Returns the heuristic score.
pub fn search(board: &Board, depth: i32, cache: &mut Cache, best_move: &mut i32) -> i32 {
    let max_tile_score = tile_score(board.max_rank());
    let score = board.evaluate();
    let mut s = Search {
        cache,
        min_prob: 1.0 / (1i64 << (depth + params().min_prob_offset)) as f64,
        pass_score: if score < max_tile_score * 2 { -i32::MAX } else { max_tile_score * 2 },
        game_over_score: -std::cmp::max(1 << 17, max_tile_score * 2),
        skip_cache: false,
    };
    let mut h = s.try_all_moves(board, depth, 1.0, Some(best_move));
    if h < 0 {
        s.pass_score = -i32::MAX;
        s.game_over_score = -(1 << 22);
        s.skip_cache = true;
        h = s.try_all_moves(board, depth, 1.0, Some(best_move));
    }
    h
}

// ---------------------------------------------------------------------------------------
// The same search on a 64-bit bitboard. Cell (x, y) is the nibble at bits 4*(15 - (4y + x)),
// so the board is exactly Board::compact() (the cache key). Moves and the heuristic come
// from 16-bit row tables built from the 20-bit ones above; columns go through a transpose.
// Visiting order and arithmetic are unchanged, so results are identical. Ranks above 15
// can't be represented: `search_fast` returns None and the caller uses `search`.

struct Rows {
    /// Row after sliding towards x = 0 (left) / x = 3 (right); bit 16 set if a merge would
    /// make a 65536.
    left: Vec<u32>,
    right: Vec<u32>,
    /// Heuristic ("descending") score of the row read from x = 0.
    score: Vec<i32>,
}

fn rows() -> &'static Rows {
    static ROWS: OnceLock<Rows> = OnceLock::new();
    ROWS.get_or_init(|| {
        let m = maps();
        let cells = |r: usize| [(r >> 12) & 15, (r >> 8) & 15, (r >> 4) & 15, r & 15];
        let pack = |c: [usize; 4]| -> u32 {
            if c.iter().any(|&x| x > 15) {
                1 << 16
            } else {
                ((c[0] << 12) | (c[1] << 8) | (c[2] << 4) | c[3]) as u32
            }
        };
        let (mut left, mut right, mut score) = (vec![0; 1 << 16], vec![0; 1 << 16], vec![0; 1 << 16]);
        for r in 0..1usize << 16 {
            let c = cells(r);
            // Left: x = 0 most significant, result unpacked with x = 3 least significant.
            let v = c.iter().fold(0usize, |v, &x| v * 32 + x);
            let mut o = m.moves[v] as usize;
            let mut out = [0usize; 4];
            for x in (0..4).rev() {
                out[x] = o % 32;
                o /= 32;
            }
            left[r] = pack(out);
            // Right: x = 3 most significant, result unpacked with x = 0 least significant.
            let v = c.iter().rev().fold(0usize, |v, &x| v * 32 + x);
            let mut o = m.moves[v] as usize;
            let mut out = [0usize; 4];
            for x in out.iter_mut() {
                *x = o % 32;
                o /= 32;
            }
            right[r] = pack(out);
            score[r] = m.scores[v_of(c)].1;
        }
        fn v_of(c: [usize; 4]) -> usize {
            c.iter().fold(0usize, |v, &x| v * 32 + x)
        }
        Rows { left, right, score }
    })
}

#[inline]
fn transpose(x: u64) -> u64 {
    let a1 = x & 0xF0F0_0F0F_F0F0_0F0F;
    let a2 = x & 0x0000_F0F0_0000_F0F0;
    let a3 = x & 0x0F0F_0000_0F0F_0000;
    let a = a1 | (a2 << 12) | (a3 >> 12);
    let b1 = a & 0xFF00_FF00_00FF_00FF;
    let b2 = a & 0x00FF_00FF_0000_0000;
    let b3 = a & 0x0000_0000_FF00_FF00;
    b1 | (b2 >> 24) | (b3 << 24)
}

#[inline]
fn row_eval(r: &Rows, b: u64) -> i32 {
    r.score[(b >> 48) as usize] + r.score[((b >> 32) & 0xffff) as usize] + r.score[((b >> 16) & 0xffff) as usize] + r.score[(b & 0xffff) as usize]
}

#[inline]
fn evaluate_fast(r: &Rows, b: u64) -> i32 {
    row_eval(r, b) + row_eval(r, transpose(b))
}

/// Apply `table` to each row; None on a 65536 merge.
#[inline]
fn rows_move(table: &[u32], b: u64) -> Option<u64> {
    let mut out = 0u64;
    for k in 0..4 {
        let v = table[((b >> (16 * k)) & 0xffff) as usize];
        if v > 0xffff {
            return None;
        }
        out |= (v as u64) << (16 * k);
    }
    Some(out)
}

/// 0 up, 1 left, 2 right, 3 down. None on a 65536 merge.
#[inline]
fn move_fast(r: &Rows, b: u64, m: usize) -> Option<u64> {
    match m {
        0 => rows_move(&r.left, transpose(b)).map(transpose),
        1 => rows_move(&r.left, b),
        2 => rows_move(&r.right, b),
        _ => rows_move(&r.right, transpose(b)).map(transpose),
    }
}

struct FastSearch<'a> {
    r: &'static Rows,
    cache: &'a mut Cache,
    min_prob: f64,
    pass_score: i32,
    game_over_score: i32,
    skip_cache: bool,
    overflow: bool,
}

impl FastSearch<'_> {
    fn try_all_tiles(&mut self, b: u64, depth: i32, prob: f32) -> i32 {
        let score = evaluate_fast(self.r, b);
        if score < self.pass_score || depth < 0 || (prob as f64) < self.min_prob {
            return score;
        }
        let empty = (0..16).filter(|i| (b >> (4 * i)) & 15 == 0).count() as i32;
        if !self.skip_cache {
            if let Some(s) = self.cache.lookup(b, prob, depth) {
                return s;
            }
        }
        let tile2_prob = ((prob / empty as f32) as f64 * 0.9) as f32;
        let tile4_prob = ((prob / empty as f32) as f64 * 0.1) as f32;
        let mut total: i32 = 0;
        for p in 0..16 {
            let shift = 4 * (15 - p);
            if (b >> shift) & 15 != 0 {
                continue;
            }
            total = (total as f64 + 0.9 * self.try_all_moves(b | 1 << shift, depth, tile2_prob, None) as f64) as i32;
            total = (total as f64 + 0.1 * self.try_all_moves(b | 2 << shift, depth, tile4_prob, None) as f64) as i32;
        }
        self.cache.update(b, prob, depth, total / empty);
        total / empty
    }

    fn try_all_moves(&mut self, b: u64, depth: i32, prob: f32, mut best_move: Option<&mut i32>) -> i32 {
        let mut best = self.game_over_score;
        if let Some(bm) = best_move.as_deref_mut() {
            *bm = -1;
        }
        let root = best_move.is_some();
        let mut scores = [i32::MIN; 4];
        for i in 0..4 {
            let Some(m) = move_fast(self.r, b, i) else {
                self.overflow = true;
                continue;
            };
            if m == b {
                continue;
            }
            let score = self.try_all_tiles(m, depth - 1, prob);
            scores[i as usize] = score;
            if best == self.game_over_score || best < score {
                best = score;
                if let Some(bm) = best_move.as_deref_mut() {
                    *bm = i as i32;
                }
            }
        }
        if root {
            ROOT_SCORES.with(|c| c.set(scores));
        }
        best
    }
}

/// `search` on a bitboard; None if the board or the search needs ranks above 15.
pub fn search_fast(board: &Board, depth: i32, cache: &mut Cache, best_move: &mut i32) -> Option<i32> {
    let b = board.bitboard_compact()?;
    let r = rows();
    let max_tile_score = tile_score(board.max_rank());
    let score = evaluate_fast(r, b);
    let mut s = FastSearch {
        r,
        cache,
        min_prob: 1.0 / (1i64 << (depth + params().min_prob_offset)) as f64,
        pass_score: if score < max_tile_score * 2 { -i32::MAX } else { max_tile_score * 2 },
        game_over_score: -std::cmp::max(1 << 17, max_tile_score * 2),
        skip_cache: false,
        overflow: false,
    };
    let mut h = s.try_all_moves(b, depth, 1.0, Some(best_move));
    if h < 0 && !s.overflow {
        s.pass_score = -i32::MAX;
        s.game_over_score = -(1 << 22);
        s.skip_cache = true;
        h = s.try_all_moves(b, depth, 1.0, Some(best_move));
    }
    (!s.overflow).then_some(h)
}

// ---------------------------------------------------------------------------------------
// Sparse chunked array of 2-byte tuple moves, file-compatible with array.h.

const CHUNK: usize = 512;
const PAGE: usize = 4096;
/// Raw TupleMove: bits 0-1 move, bits 2-15 prob (x16000); prob > 16000 = not computed.
const INVALID: u16 = 0xffff;

/// A remote copy of a table file's chunks (src/endgame_db.rs serves them from ScyllaDB).
pub trait ChunkSource: Send + Sync {
    /// Chunk `i`: Ok(None) if the file doesn't have it, Err if it can't be read now.
    fn fetch(&self, i: usize) -> anyhow::Result<Option<Vec<u16>>>;
    /// Entries `idx`, read concurrently: None if not stored (or unreadable now).
    fn entries(&self, idx: &[usize]) -> Vec<Option<u16>>;
}

pub struct TupleArray {
    size: usize,
    chunks: Vec<AtomicPtr<AtomicU16>>,
    _mapped: Option<memmap2::MmapMut>,
    /// Chunks are fetched from here on first use instead of being mapped from a file.
    remote: Option<Arc<dyn ChunkSource>>,
    /// Per chunk, with `remote`: 1 = fetched (present or not).
    fetched: Vec<AtomicU8>,
    /// With `remote`: keep nothing and compute nothing; `Tuple::suggest` reads the
    /// entries it needs from the source and treats missing ones as no suggestion.
    pure: bool,
}

unsafe impl Sync for TupleArray {}
unsafe impl Send for TupleArray {}

impl TupleArray {
    fn num_chunks(size: usize) -> usize {
        size.div_ceil(CHUNK)
    }

    fn bitmap_bytes(size: usize) -> usize {
        Self::num_chunks(size).div_ceil(8).div_ceil(PAGE) * PAGE
    }

    pub fn new(size: usize) -> Self {
        let chunks = (0..Self::num_chunks(size)).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect();
        TupleArray { size, chunks, _mapped: None, remote: None, fetched: Vec::new(), pure: false }
    }

    /// An array whose chunks are fetched from `remote` on first use. A chunk that can't be
    /// fetched reads as not computed (the table then computes the entry, as when missing).
    /// With `cache` off the array is pure: nothing kept, nothing computed (see `pure`).
    pub fn remote(size: usize, remote: Arc<dyn ChunkSource>, cache: bool) -> Self {
        if !cache {
            // Pure: no chunk index at all (get/set are never used).
            return TupleArray { size, chunks: Vec::new(), _mapped: None, remote: Some(remote), fetched: Vec::new(), pure: true };
        }
        let fetched = (0..Self::num_chunks(size)).map(|_| AtomicU8::new(0)).collect();
        TupleArray { remote: Some(remote), fetched, pure: false, ..Self::new(size) }
    }

    #[cold]
    fn fetch(&self, c: usize) -> *mut AtomicU16 {
        let remote = self.remote.as_ref().unwrap();
        let Ok(got) = remote.fetch(c) else { return std::ptr::null_mut() };
        if let Some(v) = got {
            let fresh: Box<[AtomicU16]> = v.into_iter().map(AtomicU16::new).collect();
            let fresh = Box::into_raw(fresh) as *mut AtomicU16;
            if self.chunks[c].compare_exchange(std::ptr::null_mut(), fresh, Relaxed, Relaxed).is_err() {
                drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(fresh, CHUNK)) });
            }
        }
        self.fetched[c].store(1, Relaxed);
        self.chunks[c].load(Relaxed)
    }

    /// Chunk `c`, fetching it first if it is remote and not fetched yet.
    #[inline]
    fn chunk(&self, c: usize) -> *mut AtomicU16 {
        let p = self.chunks[c].load(Relaxed);
        if p.is_null() && self.remote.is_some() && self.fetched[c].load(Relaxed) == 0 {
            return self.fetch(c);
        }
        p
    }

    /// Map an array.h file copy-on-write (like the C++ MAP_PRIVATE + copy on write).
    pub fn load(size: usize, path: &str) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mut mapped = unsafe { MmapOptions::new().map_copy(&file)? };
        let hdr: Vec<u64> = (0..4).map(|i| u64::from_le_bytes(mapped[i * 8..i * 8 + 8].try_into().unwrap())).collect();
        let nc = Self::num_chunks(size);
        if hdr[0] != 2 || hdr[1] != size as u64 || hdr[2] != nc as u64 || hdr[3] > nc as u64 {
            return Err(std::io::Error::other(format!("{path}: header mismatch {hdr:?}")));
        }
        let arr = Self::new(size);
        let bitmap_at = PAGE;
        let data_at = PAGE + Self::bitmap_bytes(size);
        let base = mapped.as_mut_ptr();
        let mut used = 0usize;
        for i in 0..nc {
            if mapped[bitmap_at + i / 8] & (1 << (i % 8)) == 0 {
                continue;
            }
            let p = unsafe { base.add(data_at + used * CHUNK * 2) } as *mut AtomicU16;
            arr.chunks[i].store(p, Relaxed);
            used += 1;
        }
        assert_eq!(used as u64, hdr[3]);
        Ok(TupleArray { _mapped: Some(mapped), ..arr })
    }

    #[inline]
    pub fn get(&self, i: usize) -> u16 {
        let p = self.chunk(i / CHUNK);
        if p.is_null() {
            INVALID
        } else {
            unsafe { (*p.add(i % CHUNK)).load(Relaxed) }
        }
    }

    #[inline]
    pub fn set(&self, i: usize, v: u16) {
        let slot = &self.chunks[i / CHUNK];
        let mut p = self.chunk(i / CHUNK);
        if p.is_null() {
            let fresh: Box<[AtomicU16]> = (0..CHUNK).map(|_| AtomicU16::new(INVALID)).collect();
            let fresh = Box::into_raw(fresh) as *mut AtomicU16;
            match slot.compare_exchange(std::ptr::null_mut(), fresh, Relaxed, Relaxed) {
                Ok(_) => p = fresh,
                Err(existing) => {
                    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(fresh, CHUNK)) });
                    p = existing;
                }
            }
        }
        unsafe { (*p.add(i % CHUNK)).store(v, Relaxed) }
    }

    /// Save in array.h format, keeping chunks with >= `threshold` of entries valid and > 0.
    /// Like the C++, never overwrites an existing file.
    pub fn save(&self, path: &str, threshold: f64) -> std::io::Result<bool> {
        let mut f = match std::fs::OpenOptions::new().write(true).create_new(true).open(path) {
            Ok(f) => std::io::BufWriter::with_capacity(1 << 24, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Ok(false),
            Err(e) => return Err(e),
        };
        let nc = Self::num_chunks(self.size);
        let mut bitmap = vec![0u8; Self::bitmap_bytes(self.size)];
        let mut used = 0u64;
        let chunk_of = |i: usize| -> Option<&[AtomicU16]> {
            let p = self.chunks[i].load(Relaxed);
            (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p, CHUNK) })
        };
        for i in 0..nc {
            if let Some(c) = chunk_of(i) {
                let valid = c.iter().filter(|v| is_valid_positive(v.load(Relaxed))).count();
                if valid as f64 / CHUNK as f64 >= threshold {
                    used += 1;
                    bitmap[i / 8] |= 1 << (i % 8);
                }
            }
        }
        let mut header = vec![0u8; PAGE];
        for (k, v) in [2u64, self.size as u64, nc as u64, used].iter().enumerate() {
            header[k * 8..k * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        f.write_all(&header)?;
        f.write_all(&bitmap)?;
        let mut buf = vec![0u8; CHUNK * 2];
        for i in 0..nc {
            if bitmap[i / 8] & (1 << (i % 8)) == 0 {
                continue;
            }
            for (k, v) in chunk_of(i).unwrap().iter().enumerate() {
                buf[k * 2..k * 2 + 2].copy_from_slice(&v.load(Relaxed).to_le_bytes());
            }
            f.write_all(&buf)?;
        }
        f.flush()?;
        Ok(true)
    }
}

#[inline]
fn prob_field(v: u16) -> u16 {
    v >> 2
}
#[inline]
fn is_valid(v: u16) -> bool {
    prob_field(v) <= 16000
}
#[inline]
fn is_valid_positive(v: u16) -> bool {
    is_valid(v) && prob_field(v) > 0
}
#[inline]
fn prob_of(v: u16) -> f32 {
    prob_field(v) as f32 * (1.0f64 / 16000.0) as f32
}
#[inline]
fn encode(m: usize, p: f32) -> u16 {
    let field = ((p * 16000.0f32) as u16) & 0x3fff;
    (field << 2) | m as u16
}

// ---------------------------------------------------------------------------------------
// Tuple tables (tuple.h).

pub trait Spec: Sync + Send + 'static {
    /// Radix per cell, row-major (T0..T15); 1 = fixed large tile.
    const R: [usize; 16];
    const MAX_ANCHOR: i32;
    const FILE: &'static str;
    fn is_regular(b: &Cells) -> bool;
    fn is_goal(b: &Cells) -> bool;
}

const fn product(r: [usize; 16]) -> usize {
    let mut p = 1;
    let mut i = 0;
    while i < 16 {
        p *= r[i];
        i += 1;
    }
    p
}

/// Two moving rows and one moving column (tuple_moves.11b).
pub struct T11;
/// Moving bottom rows and right column with six fixed tiles (tuple_moves.10a).
pub struct T10;

impl Spec for T11 {
    const R: [usize; 16] = [1, 1, 1, 9, 1, 1, 10, 9, 9, 9, 9, 9, 8, 8, 8, 8];
    const MAX_ANCHOR: i32 = 9;
    const FILE: &'static str = "tuple_moves.11b";

    fn is_regular(b: &Cells) -> bool {
        if b[0][0] == 0 || b[1][0] == 0 {
            return false;
        }
        if b[0][0] == b[1][0] || b[1][0] == b[2][0] {
            return false;
        }
        if b[0][1] <= b[1][1] || b[1][1] <= b[2][1] {
            return false;
        }
        if b[0][0] == b[0][1] || b[1][0] == b[1][1] || b[2][0] <= b[2][1] || b[1][1] == b[2][0] {
            return false;
        }
        let a = Self::MAX_ANCHOR.min(b[1][1].min(b[2][0]));
        if b[2][1] > Self::MAX_ANCHOR {
            return false;
        }
        if b[3][0] > a - 1 || b[3][1] > a - 1 {
            return false;
        }
        if b[0][2] > a - 1 || b[1][2] > a - 1 || b[2][2] > a - 1 || b[3][2] > a - 1 {
            return false;
        }
        if b[0][3] > a - 2 || b[1][3] > a - 2 || b[2][3] > a - 2 || b[3][3] > a - 2 {
            return false;
        }
        true
    }

    fn is_goal(b: &Cells) -> bool {
        let a = Self::MAX_ANCHOR.min(b[1][1].min(b[2][0]) - 1);
        b[2][1] == a
            && (b[3][0] == a
                || b[3][1] == a
                || b[0][2] == a
                || b[1][2] == a
                || b[2][2] == a
                || b[3][2] == a
                || (b[3][1] == a - 1 && (b[3][0] == a - 1 || b[3][2] == a - 1))
                || (b[3][0] == a - 1 && b[3][1] == a - 2 && b[3][2] == a - 2)
                || (b[2][2] == a - 1 && (b[1][2] == a - 1 || b[2][3] == a - 1 || b[3][2] == a - 1)))
    }
}

impl Spec for T10 {
    const R: [usize; 16] = [1, 1, 1, 10, 1, 1, 1, 9, 10, 9, 8, 8, 8, 8, 8, 8];
    const MAX_ANCHOR: i32 = 10;
    const FILE: &'static str = "tuple_moves.10a";

    fn is_regular(b: &Cells) -> bool {
        if b[0][0] == 0 || b[1][0] == 0 {
            return false;
        }
        if b[0][0] == b[1][0] || b[1][0] == b[2][0] {
            return false;
        }
        if b[0][1] == b[1][1] || b[1][1] == b[2][1] {
            return false;
        }
        if b[0][0] == b[0][1] || b[1][0] == b[1][1] {
            return false;
        }
        if b[2][0] == b[2][1] || b[2][0] <= b[3][0] {
            return false;
        }
        let a = b[0][1].min(b[1][1].min(b[2][1]));
        if a > Self::MAX_ANCHOR {
            return false;
        }
        if b[3][0] > a - 1 || b[3][1] > a - 2 || b[0][2] > a - 1 || b[1][2] > a - 2 {
            return false;
        }
        if b[2][2] > a - 3 || b[3][2] > a - 3 {
            return false;
        }
        if b[0][3] > a - 3 || b[1][3] > a - 3 || b[2][3] > a - 3 || b[3][3] > a - 3 {
            return false;
        }
        true
    }

    fn is_goal(b: &Cells) -> bool {
        let a = b[0][1].min(b[1][1].min(b[2][1]));
        (b[0][2] == a - 1
            && b[1][2] == a - 2
            && ((b[2][2] == a - 3 && (b[2][3] == a - 3 || b[3][2] == a - 3))
                || (b[1][3] == a - 3 && (b[0][3] == a - 3 || b[2][3] == a - 3))))
            || (b[3][0] == a - 1 && b[3][1] == a - 2 && b[3][2] == a - 3 && (b[2][2] == a - 3 || b[3][3] == a - 3))
    }
}

pub struct Tuple<S: Spec> {
    pub moves: TupleArray,
    _s: std::marker::PhantomData<S>,
}

const ROTATED_MOVES: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 3, 0, 2], [3, 2, 1, 0], [2, 0, 3, 1]];

impl<S: Spec> Tuple<S> {
    pub const SIZE: usize = product(S::R);

    /// Load `<dir>/<FILE>` if present, else start empty.
    pub fn open(dir: &str) -> Self {
        let path = format!("{dir}/{}", S::FILE);
        let moves = match TupleArray::load(Self::SIZE, &path) {
            Ok(a) => {
                eprintln!("loaded {path}");
                a
            }
            Err(e) => {
                eprintln!("{path}: {e}; starting empty");
                TupleArray::new(Self::SIZE)
            }
        };
        Tuple { moves, _s: std::marker::PhantomData }
    }

    /// Entries read from `remote` instead of a local file: chunks cached after their first
    /// read (missing entries computed here), or with `cache` off, only the entries a
    /// decision needs, read from `remote` each time, missing ones left to the search.
    pub fn remote(remote: Arc<dyn ChunkSource>, cache: bool) -> Self {
        Tuple { moves: TupleArray::remote(Self::SIZE, remote, cache), _s: std::marker::PhantomData }
    }

    pub fn file() -> &'static str {
        S::FILE
    }

    pub fn save(&self, dir: &str, threshold: f64) -> std::io::Result<bool> {
        self.moves.save(&format!("{dir}/{}", S::FILE), threshold)
    }

    #[inline]
    fn index(b: &Cells) -> usize {
        let mut v = 0usize;
        for i in 0..16 {
            if S::R[i] > 1 {
                v = v * S::R[i] + b[i % 4][i / 4] as usize;
            }
        }
        v
    }

    fn prefill(b: &mut Cells) {
        let mut r = 15;
        for i in 0..16 {
            if S::R[i] == 1 {
                b[i % 4][i / 4] = r;
                r -= 1;
            }
        }
    }

    #[inline]
    fn same_tops(b: &Cells, parent: &Cells) -> bool {
        (0..16).all(|i| S::R[i] != 1 || b[i % 4][i / 4] == parent[i % 4][i / 4])
    }

    fn try_tiles(&self, b: &mut Board) -> f32 {
        let mut empty = 0;
        let (mut t2, mut t4) = (0f32, 0f32);
        let cells = (2..N).flat_map(|y| (0..N - 1).map(move |x| (x, y))).chain((0..N).map(|y| (3, y)));
        for (x, y) in cells {
            if b.b[x][y] != 0 {
                continue;
            }
            empty += 1;
            b.b[x][y] = 1;
            t2 += self.try_moves(b);
            b.b[x][y] = 2;
            t4 += self.try_moves(b);
            b.b[x][y] = 0;
        }
        ((t2 as f64 * 0.9 + t4 as f64 * 0.1) / empty as f64) as f32
    }

    fn try_moves(&self, b: &Board) -> f32 {
        let v = Self::index(&b.b);
        let e = self.moves.get(v);
        if is_valid(e) {
            return prob_of(e);
        }
        let (mut max_prob, mut max_move) = (0f32, 0usize);
        for m in 0..4 {
            let mut n = *b;
            let prob = if !n.do_move(m) || !S::is_regular(&n.b) || !Self::same_tops(&n.b, &b.b) {
                0.0
            } else if S::is_goal(&n.b) {
                1.0
            } else {
                self.try_tiles(&mut n)
            };
            if max_prob < prob {
                max_prob = prob;
                max_move = m;
            }
        }
        let e = encode(max_move, max_prob);
        self.moves.set(v, e);
        prob_of(e)
    }

    fn board_suggest(&self, b: &mut Board, m: &mut usize) -> f32 {
        for i in 0..2 {
            if S::is_regular(&b.b) && !S::is_goal(&b.b) {
                let v = Self::index(&b.b);
                if !is_valid(self.moves.get(v)) {
                    let mut p = *b;
                    Self::prefill(&mut p.b);
                    self.try_moves(&p);
                }
                let e = self.moves.get(v);
                *m = (e & 3) as usize;
                if i == 1 {
                    *m = if *m < 2 { 1 - *m } else { 5 - *m };
                    b.transpose();
                }
                return prob_of(e);
            }
            b.transpose();
        }
        0.0
    }

    /// Best move over the 8 symmetries and its success probability (0 if not applicable).
    pub fn suggest(&self, board: &Board, mv: &mut i32) -> f32 {
        if self.moves.pure {
            return self.suggest_remote(board, mv);
        }
        let mut b = *board;
        let mut max_prob = 0f32;
        for (d, rot) in ROTATED_MOVES.iter().enumerate() {
            if d > 0 {
                b.rotate();
            }
            let mut m = 0usize;
            let prob = self.board_suggest(&mut b, &mut m);
            if max_prob < prob {
                max_prob = prob;
                *mv = rot[m] as i32;
            }
        }
        max_prob
    }
}

impl<S: Spec> Tuple<S> {
    /// `suggest` for a pure remote table: the entry of each orientation where the board is
    /// regular (at most 8), read in one concurrent batch. Entries not stored count as no
    /// suggestion instead of being computed.
    fn suggest_remote(&self, board: &Board, mv: &mut i32) -> f32 {
        // (entry index, rotation, transposed)
        let mut cands: Vec<(usize, usize, bool)> = Vec::with_capacity(4);
        let mut b = *board;
        for d in 0..4 {
            if d > 0 {
                b.rotate();
            }
            let mut c = b;
            for t in [false, true] {
                if S::is_regular(&c.b) && !S::is_goal(&c.b) {
                    cands.push((Self::index(&c.b), d, t));
                    break;
                }
                c.transpose();
            }
        }
        if cands.is_empty() {
            return 0.0;
        }
        let idx: Vec<usize> = cands.iter().map(|c| c.0).collect();
        let got = self.moves.remote.as_ref().unwrap().entries(&idx);
        let mut max_prob = 0f32;
        for (&(_, d, t), e) in cands.iter().zip(got) {
            let Some(e) = e.filter(|&e| is_valid(e)) else { continue };
            let mut m = (e & 3) as usize;
            if t {
                m = if m < 2 { 1 - m } else { 5 - m };
            }
            let prob = prob_of(e);
            if max_prob < prob {
                max_prob = prob;
                *mv = ROTATED_MOVES[d][m] as i32;
            }
        }
        max_prob
    }
}

// ---------------------------------------------------------------------------------------
// Playing games (2048.cc main loop).

pub struct Tables {
    pub t11: Tuple<T11>,
    pub t10: Tuple<T10>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    /// An exact endgame table (src/endgame.rs).
    Endgame,
    Tuple11,
    Tuple10,
    Search,
}

/// SuggestMove: big table if confident, then the small one, else expectimax.
pub fn suggest_move(t: &Tables, board: &Board, depth: i32, cache: &mut Cache, m: &mut i32) -> (Source, f32) {
    let p = t.t11.suggest(board, m);
    if p > params().t11 {
        return (Source::Tuple11, p);
    }
    let p = t.t10.suggest(board, m);
    if p > params().t10 {
        return (Source::Tuple10, p);
    }
    let h = match search_fast(board, depth, cache, m) {
        Some(h) => h,
        None => search(board, depth, cache, m),
    };
    (Source::Search, h as f32)
}

pub struct Game {
    pub board: Board,
    pub rng: GlibcRand,
    pub num_4_tiles: i32,
    pub rand_xy: Option<(usize, usize)>,
    pub moves: u64,
}

impl Game {
    pub fn new(seed: u32) -> Self {
        let mut g = Game { board: Board::default(), rng: GlibcRand::new(seed), num_4_tiles: 0, rand_xy: None, moves: 0 };
        g.spawn();
        g.spawn();
        g
    }

    pub fn spawn(&mut self) -> bool {
        let mut empty = [0usize; 16];
        let mut n = 0;
        for y in 0..N {
            for x in 0..N {
                if self.board.b[x][y] == 0 {
                    empty[n] = x + y * N;
                    n += 1;
                }
            }
        }
        if n == 0 {
            return false;
        }
        let r = self.rng.next() as usize % n;
        let (x, y) = (empty[r] % N, empty[r] / N);
        let four = self.rng.next() % 10 == 0;
        self.board.b[x][y] = 1 + four as i32;
        self.num_4_tiles += four as i32;
        self.rand_xy = Some((x, y));
        true
    }

    pub fn score(&self) -> i64 {
        let s: i64 = self.board.b.iter().flatten().filter(|&&r| r > 1).map(|&r| ((r - 1) as i64) << r).sum();
        s - self.num_4_tiles as i64 * 4
    }

    pub fn sum(&self) -> i64 {
        self.board.b.iter().flatten().filter(|&&r| r > 0).map(|&r| 1i64 << r).sum()
    }

    /// Play to the end. `first` may decide a move before the usual lookups and search
    /// (endgame tables); `on_move` sees every decision (for logging).
    pub fn play(
        &mut self,
        t: &Tables,
        depth: i32,
        cache: &mut Cache,
        mut first: impl FnMut(&Board) -> Option<(f32, i32)>,
        mut on_move: impl FnMut(&Game, i32, Source, f32),
    ) {
        cache.clear();
        loop {
            let mut m = 0i32;
            let (src, prob) = match first(&self.board) {
                Some((p, mv)) => {
                    m = mv;
                    (Source::Endgame, p)
                }
                None => suggest_move(t, &self.board, depth, cache, &mut m),
            };
            on_move(self, m, src, prob);
            if m < 0 {
                break;
            }
            let moved = self.board.do_move(m as usize);
            assert!(moved, "suggested move {m} does not move");
            self.moves += 1;
            if !self.spawn() {
                break;
            }
        }
    }

    /// The C++ end-of-game report: board, then "score .. max .. sum ..".
    pub fn report(&self) -> String {
        let mut s = String::new();
        self.board.show(&mut s, self.rand_xy);
        s.push_str(&format!("score {} max {} sum {}\n", self.score(), 1i64 << self.board.max_rank(), self.sum()));
        s
    }
}
