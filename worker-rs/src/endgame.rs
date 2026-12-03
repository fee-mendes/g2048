//! Exact endgame solver: P(starting the final merge cascade) under optimal play, restricted
//! to moves that keep every "big" tile (rank >= `big`) in place, like their lookup tables. Every empty cell can receive a spawn (2 with 0.9, 4 with 0.1).
//! Success: a move merges two big tiles, or leaves two equal big tiles side by side (the
//! next big tile was built next to its twin). The cascade of merges up to 65536 from
//! there is a handful of near-forced moves left to the regular search.
//!
//! Boards are u64 bitboards, 4 bits per cell, cell i = row i/4, column i%4 at bits 4i..4i+4.
//! Ranks are at most 15 (32768); making rank 16 is the win.
//!
//! States are memoized per pre-move board. Tile sum grows by 2 or 4 per spawn and moves
//! preserve it, so there are no cycles and the recursion depth is bounded by the spawns.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
pub struct MulHasher(u64);
impl Hasher for MulHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, v: u64) {
        let h = (v ^ (v >> 29)).wrapping_mul(0xbf58476d1ce4e5b9);
        self.0 = (h ^ (h >> 32)).wrapping_mul(0x94d049bb133111eb);
    }
}
pub type Memo = HashMap<u64, f32, BuildHasherDefault<MulHasher>>;

/// Result of sliding one 4-cell line towards cell 0.
#[derive(Clone, Copy, Default)]
struct LineMove {
    out: u16,
    /// A big tile moved without a big merge in the line.
    breaks: bool,
    /// The move reaches the goal in this line.
    success: bool,
}

pub struct Solver {
    big: u8,
    /// States whose tile sum exceeds this count as lost (unbounded by default).
    pub max_sum: u32,
    lines: Vec<LineMove>,
    /// Two equal big tiles side by side count as success (off in `build_to`).
    pair_wins: bool,
    /// Give up (return an empty solution with `aborted` set) once a layer is bigger than this.
    pub max_layer: usize,
    /// Write layers in the compact form (see `Packing`); only for tables whose big tiles
    /// never move (Mode::Fixed, success on any big merge).
    pub packing: Option<Packing>,
    pub memo: Memo,
}

/// How big tiles (rank >= big) may move before the cascade starts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Never (like their lookup tables).
    Fixed,
    /// Only to close a gap opened by a merge ahead of them in the same line.
    Follow,
    /// Any legal move: exact optimal play (an upper bound for every strategy).
    Free,
}

/// Success in a line: a big merge (unless `cascade`, where big tiles may merge on the way)
/// or making a tile of rank `target`.
fn slide_line(line: [u8; 4], big: u8, mode: Mode, target: u8, cascade: bool) -> LineMove {
    let tiles: Vec<(u8, usize)> = (0..4).filter(|&i| line[i] != 0).map(|i| (line[i], i)).collect();
    let mut out = [0u8; 4];
    let (mut slid, mut big_merge, mut merged, mut success) = (false, false, false, false);
    let (mut i, mut j) = (0, 0);
    while i < tiles.len() {
        let (r, from) = tiles[i];
        let moved = r >= big && from != j;
        slid |= match mode {
            Mode::Fixed => moved,
            Mode::Follow => moved && !merged,
            Mode::Free => false,
        };
        if i + 1 < tiles.len() && tiles[i + 1].0 == r {
            // The leading tile lands in j and absorbs the next one.
            big_merge |= r >= big;
            success |= (r >= big && !cascade) || r + 1 == target;
            merged = true;
            out[j] = (r + 1).min(15);
            i += 2;
        } else {
            out[j] = r;
            i += 1;
        }
        j += 1;
    }
    let out = out.iter().enumerate().fold(0u16, |v, (k, &r)| v | (r as u16) << (4 * k));
    LineMove { out, breaks: slid && !big_merge, success }
}

impl Solver {
    pub fn new(big: u8) -> Self {
        Self::with_mode(big, Mode::Fixed)
    }

    pub fn with_mode(big: u8, mode: Mode) -> Self {
        Self::with_target(big, mode, 0)
    }

    /// With `target` > 0, making a tile of that rank also counts as success (the next phase
    /// has been reached), e.g. big = 11, target = 10: build a 1024 below fixed 32768..2048.
    pub fn with_target(big: u8, mode: Mode, target: u8) -> Self {
        Self::build(big, mode, target, false)
    }

    /// Success only when a tile of rank `target` is made; big tiles stay in place except
    /// to merge with each other on the way (and to close the gaps those merges open).
    /// E.g. big = 8, target = 14 in a squeezed 16384 build: make a 256 next to the chain
    /// 256..8192 and cascade it into the 16384.
    pub fn build_to(big: u8, target: u8) -> Self {
        Self::build(big, Mode::Fixed, target, true)
    }

    fn build(big: u8, mode: Mode, target: u8, cascade: bool) -> Self {
        let lines = (0..1u32 << 16)
            .map(|v| {
                let line = [v as u8 & 15, (v >> 4) as u8 & 15, (v >> 8) as u8 & 15, (v >> 12) as u8 & 15];
                slide_line(line, big, mode, target, cascade)
            })
            .collect();
        Solver { big, lines, max_sum: u32::MAX, pair_wins: !cascade, max_layer: usize::MAX, packing: None, memo: Memo::default() }
    }

    pub fn big(&self) -> u8 {
        self.big
    }

    /// Cells of line k for move m (0 up, 1 left, 2 right, 3 down), from the wall outwards.
    #[inline]
    fn cell(m: usize, k: usize, i: usize) -> usize {
        match m {
            0 => i * 4 + k,
            1 => k * 4 + i,
            2 => k * 4 + 3 - i,
            _ => (3 - i) * 4 + k,
        }
    }

    /// Two equal adjacent big tiles: the missing big tile has been built next to its twin,
    /// and the cascade of merges up to 65536 can start. Counted as success; the cascade
    /// itself is a handful of forced merges that the regular search plays.
    #[inline]
    fn big_pair(&self, b: u64) -> bool {
        for i in 0..16 {
            let r = (b >> (4 * i)) & 15;
            if r < self.big as u64 {
                continue;
            }
            if i % 4 < 3 && (b >> (4 * (i + 1))) & 15 == r {
                return true;
            }
            if i < 12 && (b >> (4 * (i + 4))) & 15 == r {
                return true;
            }
        }
        false
    }

    /// Apply move m. None if illegal (nothing moves, or a big tile would slide).
    /// Some((board, won)).
    #[inline]
    pub fn apply(&self, b: u64, m: usize) -> Option<(u64, bool)> {
        let mut nb = 0u64;
        let mut won = false;
        for k in 0..4 {
            let mut v = 0u16;
            for i in 0..4 {
                v |= (((b >> (4 * Self::cell(m, k, i))) & 15) as u16) << (4 * i);
            }
            let lm = self.lines[v as usize];
            if lm.breaks {
                return None;
            }
            won |= lm.success;
            for i in 0..4 {
                nb |= (((lm.out >> (4 * i)) & 15) as u64) << (4 * Self::cell(m, k, i));
            }
        }
        if won || (self.pair_wins && self.big_pair(nb)) {
            return Some((nb, true));
        }
        (nb != b).then_some((nb, false))
    }

    /// Optimal success probability and move (-1 if none) from pre-move board `b`.
    pub fn best(&mut self, b: u64) -> (f32, i32) {
        let mut best = (0f32, -1);
        for m in 0..4 {
            if let Some((nb, won)) = self.apply(b, m) {
                let p = if won { 1.0 } else { self.chance(nb) };
                if p > best.0 || best.1 < 0 {
                    best = (p, m as i32);
                }
            }
        }
        best
    }

    /// Value of a pre-move board.
    pub fn value(&mut self, b: u64) -> f32 {
        if let Some(&v) = self.memo.get(&b) {
            return v;
        }
        if tile_sum(b) > self.max_sum {
            return 0.0;
        }
        let v = self.best(b).0;
        self.memo.insert(b, v);
        v
    }

    /// Expected value over spawns of an afterstate.
    fn chance(&mut self, a: u64) -> f32 {
        let mut n = 0;
        let mut total = 0f64;
        for i in 0..16 {
            if (a >> (4 * i)) & 15 != 0 {
                continue;
            }
            n += 1;
            total += 0.9 * self.value(a | 1 << (4 * i)) as f64;
            total += 0.1 * self.value(a | 2 << (4 * i)) as f64;
        }
        (total / n as f64) as f32
    }
}

/// Row-major exponents -> bitboard. Ranks above 15 are not representable here.
pub fn pack(cells: &[u8; 16]) -> u64 {
    cells.iter().enumerate().fold(0u64, |v, (i, &r)| v | (r as u64) << (4 * i))
}

pub fn unpack(b: u64) -> [u8; 16] {
    let mut c = [0u8; 16];
    for (i, x) in c.iter_mut().enumerate() {
        *x = ((b >> (4 * i)) & 15) as u8;
    }
    c
}

// ---------------------------------------------------------------------------------------
// Layered solver. Afterstates are grouped by tile sum: a move keeps the sum, a spawn adds
// 2 or 4, so layer s depends only on layers s+2 and s+4. Forward pass: enumerate every
// afterstate reachable from the entry board, layer by layer (sorted, deduplicated).
// Backward pass: value each layer in parallel from the two above it.

use rayon::prelude::*;

pub fn tile_sum(b: u64) -> u32 {
    (0..16).map(|i| ((b >> (4 * i)) & 15) as u32).filter(|&r| r > 0).map(|r| 1u32 << r).sum()
}

/// Open-addressing index of one layer: key -> value. Keys are never 0 (boards have tiles).
struct Index {
    keys: Vec<u64>,
    vals: Vec<f32>,
    mask: usize,
}

impl Index {
    fn new(keys: &[u64], vals: &[f32]) -> Self {
        let cap = (keys.len() * 2).next_power_of_two().max(16);
        let mut ix = Index { keys: vec![0; cap], vals: vec![0.0; cap], mask: cap - 1 };
        for (&k, &v) in keys.iter().zip(vals) {
            let mut i = Self::slot(k) & ix.mask;
            while ix.keys[i] != 0 {
                i = (i + 1) & ix.mask;
            }
            ix.keys[i] = k;
            ix.vals[i] = v;
        }
        ix
    }

    #[inline]
    fn slot(k: u64) -> usize {
        let h = (k ^ (k >> 31)).wrapping_mul(0x9e3779b97f4a7c15);
        (h ^ (h >> 29)) as usize
    }

    #[inline]
    fn get(&self, k: u64) -> Option<f32> {
        let mut i = Self::slot(k) & self.mask;
        loop {
            let x = self.keys[i];
            if x == k {
                return Some(self.vals[i]);
            }
            if x == 0 {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }
}

/// A solved endgame: afterstates by layer (layer k holds tile sum base + 2k), sorted keys
/// with their success probabilities. Kept in memory, or as files `<k>.keys` / `<k>.vals`
/// (raw little-endian u64 / f32) in a directory when too big for RAM.
pub struct Layers {
    /// The forward pass hit `max_layer`; nothing was solved.
    pub aborted: bool,
    pub base: u32,
    pub counts: Vec<usize>,
    mem: Vec<(Vec<u64>, Vec<f32>)>,
    maps: Vec<(memmap2::Mmap, memmap2::Mmap)>,
    packing: Option<Packing>,
}

/// Compact on-disk form for tables whose big tiles never move: keys keep only the free
/// cells (4 bits each, `rec` bytes per key, files `<k>.kp`) and values are u16 (`<k>.v16`,
/// probability * 65535). Keys in a file are sorted by their packed value.
#[derive(Clone)]
pub struct Packing {
    layout: u64,
    free: Vec<usize>,
    rec: usize,
}

impl Packing {
    pub fn new(layout: u64) -> Self {
        let free: Vec<usize> = (0..16).filter(|&i| (layout >> (4 * i)) & 15 == 0).collect();
        let rec = (4 * free.len()).div_ceil(8);
        Packing { layout, free, rec }
    }

    pub fn layout(&self) -> u64 {
        self.layout
    }

    /// Bytes per packed key.
    pub fn rec(&self) -> usize {
        self.rec
    }

    #[inline]
    pub fn pack(&self, b: u64) -> u64 {
        self.free.iter().enumerate().fold(0u64, |p, (i, &c)| p | ((b >> (4 * c)) & 15) << (4 * i))
    }

    #[inline]
    pub fn unpack(&self, p: u64) -> u64 {
        self.free.iter().enumerate().fold(self.layout, |b, (i, &c)| b | ((p >> (4 * i)) & 15) << (4 * c))
    }

    #[inline]
    pub fn fixed_match(&self, b: u64) -> bool {
        let mask = (0..16).filter(|i| !self.free.contains(i)).fold(0u64, |m, i| m | 15 << (4 * i));
        b & mask == self.layout
    }

    fn write_keys(&self, path: &std::path::Path, boards: &[u64]) {
        let mut packed: Vec<u64> = boards.par_iter().map(|&b| self.pack(b)).collect();
        packed.par_sort_unstable();
        let mut bytes = Vec::with_capacity(packed.len() * self.rec);
        for &p in &packed {
            bytes.extend_from_slice(&p.to_le_bytes()[..self.rec]);
        }
        std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }

    fn read_keys(&self, path: &std::path::Path) -> Vec<u64> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        bytes
            .par_chunks(self.rec)
            .map(|c| {
                let mut x = [0u8; 8];
                x[..self.rec].copy_from_slice(c);
                self.unpack(u64::from_le_bytes(x))
            })
            .collect()
    }

    fn write_vals(path: &std::path::Path, vals: &[f32]) {
        let v: Vec<u16> = vals.iter().map(|&p| (p.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
        write_raw(path, &v);
    }

    /// Binary search for packed key `p` in a mapped key file.
    pub fn find(&self, keys: &[u8], p: u64) -> Option<usize> {
        let at = |i: usize| {
            let mut x = [0u8; 8];
            x[..self.rec].copy_from_slice(&keys[i * self.rec..(i + 1) * self.rec]);
            u64::from_le_bytes(x)
        };
        let (mut lo, mut hi) = (0usize, keys.len() / self.rec);
        while lo < hi {
            let mid = (lo + hi) / 2;
            match at(mid).cmp(&p) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }
}

fn write_raw<T: Copy>(path: &std::path::Path, v: &[T]) {
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

fn read_raw<T: Copy + Default>(path: &std::path::Path) -> Vec<T> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let n = bytes.len() / std::mem::size_of::<T>();
    let mut v = vec![T::default(); n];
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr() as *mut u8, bytes.len()) };
    v
}

impl Layers {
    /// Map a solved directory (written by `solve_layers` with a directory).
    pub fn open(dir: &std::path::Path) -> std::io::Result<Self> {
        let meta = std::fs::read_to_string(dir.join("meta"))?;
        let mut it = meta.split_whitespace().map(|x| x.parse::<usize>().unwrap());
        let base = it.next().unwrap() as u32;
        let counts: Vec<usize> = it.collect();
        let packing = std::fs::read_to_string(dir.join("packing"))
            .ok()
            .map(|h| Packing::new(u64::from_str_radix(h.trim(), 16).unwrap()));
        let (ke, ve) = if packing.is_some() { ("kp", "v16") } else { ("keys", "vals") };
        let mut maps = Vec::new();
        for k in 0..counts.len() {
            let m = |ext: &str| -> std::io::Result<memmap2::Mmap> {
                let f = std::fs::File::open(dir.join(format!("{k}.{ext}")))?;
                if f.metadata()?.len() == 0 {
                    // Empty layer: mmap can't map 0 bytes.
                    return memmap2::MmapOptions::new().len(1).map_anon()?.make_read_only();
                }
                unsafe { memmap2::Mmap::map(&f) }
            };
            maps.push((m(ke)?, m(ve)?));
        }
        Ok(Layers { aborted: false, base, counts, mem: Vec::new(), maps, packing })
    }

    fn layer_keys(&self, k: usize) -> &[u64] {
        if !self.mem.is_empty() {
            return &self.mem[k].0;
        }
        let m = &self.maps[k].0;
        unsafe { std::slice::from_raw_parts(m.as_ptr() as *const u64, m.len() / 8) }
    }

    fn layer_vals(&self, k: usize) -> &[f32] {
        if !self.mem.is_empty() {
            return &self.mem[k].1;
        }
        let m = &self.maps[k].1;
        unsafe { std::slice::from_raw_parts(m.as_ptr() as *const f32, m.len() / 4) }
    }

    /// Success probability of afterstate `a` (0 if it was never reachable).
    pub fn value(&self, a: u64) -> f32 {
        let s = tile_sum(a);
        if s < self.base || (s - self.base) as usize / 2 >= self.counts.len() {
            return 0.0;
        }
        let k = (s - self.base) as usize / 2;
        if let Some(pk) = &self.packing {
            if self.counts[k] == 0 || !pk.fixed_match(a) {
                return 0.0;
            }
            let v = &self.maps[k].1;
            return match pk.find(&self.maps[k].0[..self.counts[k] * pk.rec], pk.pack(a)) {
                Some(i) => u16::from_le_bytes([v[2 * i], v[2 * i + 1]]) as f32 / 65535.0,
                None => 0.0,
            };
        }
        match self.layer_keys(k).binary_search(&a) {
            Ok(i) => self.layer_vals(k)[i],
            Err(_) => 0.0,
        }
    }

    pub fn states(&self) -> usize {
        self.counts.iter().sum()
    }
}

impl Solver {
    /// Every legal (afterstate, won) for each spawn of afterstate `a`: calls f(tile, cell, move, result).
    #[inline]
    fn for_each_reply(&self, a: u64, mut f: impl FnMut(u64, usize, Option<(u64, bool)>)) {
        for i in 0..16 {
            if (a >> (4 * i)) & 15 != 0 {
                continue;
            }
            for t in [1u64, 2] {
                let p = a | t << (4 * i);
                for m in 0..4 {
                    f(t, i, self.apply(p, m));
                }
            }
        }
    }

    /// Value of afterstate `a` from the indices of the two layers above it.
    #[inline]
    fn afterstate_value(&self, a: u64, two: &Index, four: &Index) -> f32 {
        // Per spawn: best reply; average over cells with 0.9/0.1 weights.
        let mut best = [[0f32; 2]; 16];
        self.for_each_reply(a, |t, i, r| {
            let v = match r {
                None => return,
                Some((_, true)) => 1.0,
                Some((nb, false)) => {
                    let ix = if t == 1 { two } else { four };
                    ix.get(nb).unwrap_or_else(|| {
                        assert!(tile_sum(nb) > self.max_sum, "reply {nb:016x} not enumerated");
                        0.0 // beyond the sum cap: lost
                    })
                }
            };
            let slot = &mut best[i][t as usize - 1];
            if v > *slot {
                *slot = v;
            }
        });
        let mut n = 0;
        let mut total = 0f64;
        for (i, b) in best.iter().enumerate() {
            if (a >> (4 * i)) & 15 == 0 {
                n += 1;
                total += 0.9 * b[0] as f64 + 0.1 * b[1] as f64;
            }
        }
        (total / n as f64) as f32
    }

    /// Forward enumeration + backward values of everything reachable from pre-move board
    /// `entry`. With `dir`, layers are written there as they are finished and only three
    /// are held in memory at a time.
    pub fn solve_layers(&self, entry: u64, dir: Option<&std::path::Path>, verbose: bool) -> Layers {
        self.solve_seeds(&[entry], dir, verbose)
    }

    /// Like `solve_layers`, from many pre-move boards at once (e.g. every small-tile
    /// arrangement under a layout of big tiles, see `seeds`).
    pub fn solve_seeds(&self, seeds: &[u64], dir: Option<&std::path::Path>, verbose: bool) -> Layers {
        let base = seeds.iter().map(|&b| tile_sum(b)).min().expect("no seeds");
        if let Some(d) = dir {
            std::fs::create_dir_all(d).unwrap();
        }
        let path = |k: usize, ext: &str| dir.unwrap().join(format!("{k}.{ext}"));
        let mut mem: Vec<(Vec<u64>, Vec<f32>)> = Vec::new();
        let mut counts: Vec<usize> = Vec::new();
        let afters: Vec<(usize, u64)> = seeds
            .par_iter()
            .flat_map_iter(|&b| {
                let k = ((tile_sum(b) - base) / 2) as usize;
                (0..4).filter_map(move |m| self.apply(b, m)).filter(|r| !r.1).map(move |r| (k, r.0))
            })
            .collect();
        let top = afters.iter().map(|x| x.0).max().unwrap_or(0);
        let mut pending: Vec<Vec<u64>> = vec![Vec::new(); top + 3];
        for (k, a) in afters {
            pending[k].push(a);
        }
        let t = std::time::Instant::now();
        let mut k = 0;
        loop {
            let mut layer = std::mem::take(&mut pending[k]);
            layer.par_sort_unstable();
            layer.dedup();
            layer.shrink_to_fit();
            if layer.len() > self.max_layer {
                return Layers { aborted: true, base, counts: Vec::new(), mem: Vec::new(), maps: Vec::new(), packing: None };
            }
            pending.resize(pending.len().max(k + 3), Vec::new());
            let (two, four) = layer
                .par_chunks(1 << 14)
                .map(|chunk| {
                    let (mut two, mut four) = (Vec::new(), Vec::new());
                    for &a in chunk {
                        self.for_each_reply(a, |t, _, r| {
                            if let Some((nb, false)) = r {
                                if t == 1 { two.push(nb) } else { four.push(nb) }
                            }
                        });
                    }
                    two.sort_unstable();
                    two.dedup();
                    four.sort_unstable();
                    four.dedup();
                    (two, four)
                })
                .reduce(
                    || (Vec::new(), Vec::new()),
                    |mut x, y| {
                        x.0.extend(y.0);
                        x.1.extend(y.1);
                        x
                    },
                );
            let sum = base + 2 * k as u32;
            if sum + 2 <= self.max_sum {
                pending[k + 1].extend(two);
            }
            if sum + 4 <= self.max_sum {
                pending[k + 2].extend(four);
            }
            if verbose && !layer.is_empty() && (k % 32 == 0 || layer.len() > 1 << 22 && k % 8 == 0) {
                eprintln!("fwd sum {} states {} ({:.0}s)", sum, layer.len(), t.elapsed().as_secs_f64());
            }
            counts.push(layer.len());
            match (dir, &self.packing) {
                (Some(_), Some(pk)) => pk.write_keys(&path(k, "kp"), &layer),
                (Some(_), None) => write_raw(&path(k, "keys"), &layer),
                (None, _) => mem.push((layer, Vec::new())),
            }
            k += 1;
            if pending[k..].iter().all(|p| p.is_empty()) {
                break;
            }
        }
        let n = counts.len();
        let empty = Index::new(&[], &[]);
        let (mut up1, mut up2) = (Index::new(&[], &[]), Index::new(&[], &[]));
        for k in (0..n).rev() {
            let keys = match (dir, &self.packing) {
                (Some(_), Some(pk)) => pk.read_keys(&path(k, "kp")),
                (Some(_), None) => read_raw::<u64>(&path(k, "keys")),
                (None, _) => std::mem::take(&mut mem[k].0),
            };
            let vals: Vec<f32> = keys.par_iter().map(|&a| self.afterstate_value(a, &up1, &up2)).collect();
            if verbose && (k % 32 == 0 || keys.len() > 1 << 22 && k % 8 == 0) {
                eprintln!("bwd sum {} ({:.0}s)", base + 2 * k as u32, t.elapsed().as_secs_f64());
            }
            let ix = if k > 0 { Index::new(&keys, &vals) } else { Index::new(&[], &[]) };
            up2 = std::mem::replace(&mut up1, ix);
            match (dir, &self.packing) {
                (Some(_), Some(_)) => Packing::write_vals(&path(k, "v16"), &vals),
                (Some(_), None) => write_raw(&path(k, "vals"), &vals),
                (None, _) => mem[k] = (keys, vals),
            }
        }
        drop((up1, up2, empty));
        match dir {
            Some(d) => {
                let meta: Vec<String> = std::iter::once(base as usize).chain(counts.iter().copied()).map(|x| x.to_string()).collect();
                std::fs::write(d.join("meta"), meta.join(" ")).unwrap();
                if let Some(pk) = &self.packing {
                    std::fs::write(d.join("packing"), format!("{:016x}\n", pk.layout)).unwrap();
                }
                Layers::open(d).unwrap()
            }
            None => Layers { aborted: false, base, counts, mem, maps: Vec::new(), packing: None },
        }
    }

    /// Best move from pre-move board `b` given solved layers.
    pub fn best_from(&self, layers: &Layers, b: u64) -> (f32, i32) {
        let mut best = (0f32, -1);
        for m in 0..4 {
            if let Some((nb, won)) = self.apply(b, m) {
                let p = if won { 1.0 } else { layers.value(nb) };
                if p > best.0 || best.1 < 0 {
                    best = (p, m as i32);
                }
            }
        }
        best
    }
}

/// Every pre-move board with the big tiles of `layout` in place and small tiles (rank
/// below `big`) summing to at most `budget` in the free cells.
pub fn seeds(layout: u64, big: u8, budget: u32) -> Vec<u64> {
    let free: Vec<usize> = (0..16).filter(|&i| (layout >> (4 * i)) & 15 == 0).collect();
    let mut out = Vec::new();
    fn go(free: &[usize], b: u64, budget: u32, big: u8, out: &mut Vec<u64>) {
        let Some((&c, rest)) = free.split_first() else {
            out.push(b);
            return;
        };
        go(rest, b, budget, big, out);
        for r in 1..big {
            let v = 1u32 << r;
            if v > budget {
                break;
            }
            go(rest, b | (r as u64) << (4 * c), budget - v, big, out);
        }
    }
    go(&free, layout, budget, big, &mut out);
    out
}

// ---------------------------------------------------------------------------------------
// Symmetries and solved tables used in play.

/// Cell i -> cell under symmetry t (t % 4 quarter turns clockwise, then a mirror if t >= 4).
fn sym_cell(t: usize, i: usize) -> usize {
    let (mut x, mut y) = (i % 4, i / 4);
    for _ in 0..t % 4 {
        (x, y) = (3 - y, x);
    }
    if t >= 4 {
        x = 3 - x;
    }
    y * 4 + x
}

pub fn transform(t: usize, b: u64) -> u64 {
    (0..16).fold(0u64, |v, i| v | ((b >> (4 * i)) & 15) << (4 * sym_cell(t, i)))
}

/// Move index (0 up, 1 left, 2 right, 3 down) after symmetry t.
pub fn sym_move(t: usize, m: usize) -> usize {
    let (mut dx, mut dy): (i32, i32) = [(0, -1), (-1, 0), (1, 0), (0, 1)][m];
    for _ in 0..t % 4 {
        (dx, dy) = (-dy, dx);
    }
    if t >= 4 {
        dx = -dx;
    }
    match (dx, dy) {
        (0, -1) => 0,
        (-1, 0) => 1,
        (1, 0) => 2,
        _ => 3,
    }
}

/// Big tiles only (rank >= big).
pub fn bigs(b: u64, big: u8) -> u64 {
    (0..16).fold(0u64, |v, i| {
        let r = (b >> (4 * i)) & 15;
        if r >= big as u64 { v | r << (4 * i) } else { v }
    })
}

/// Orientation-independent form of a layout: the smallest of its 8 images.
pub fn canonical(layout: u64) -> u64 {
    (0..8).map(|t| transform(t, layout)).min().unwrap()
}

/// A solved table for one layout of big tiles, stored in a directory with a `table` file:
/// "<layout hex> <big> <mode> <target>".
pub struct Table {
    pub layout: u64,
    pub solver: Solver,
    pub layers: Layers,
}

impl Table {
    pub fn open(dir: &std::path::Path) -> std::io::Result<Self> {
        let (layout, solver) = Self::describe(&std::fs::read_to_string(dir.join("table"))?);
        Ok(Table { layout, solver, layers: Layers::open(dir)? })
    }

    /// Layout and solver from a `table` file's contents.
    pub fn describe(desc: &str) -> (u64, Solver) {
        let f: Vec<&str> = desc.split_whitespace().collect();
        let layout = u64::from_str_radix(f[0], 16).unwrap();
        let big: u8 = f[1].parse().unwrap();
        let mode = match f[2] {
            "fixed" => Mode::Fixed,
            "follow" => Mode::Follow,
            _ => Mode::Free,
        };
        let target: u8 = f[3].parse().unwrap();
        (layout, Solver::with_target(big, mode, target))
    }

    /// If `b` (row-major bitboard) has exactly this table's big tiles in some orientation:
    /// (success probability, move in `b`'s orientation) of the best restricted move.
    pub fn suggest(&self, b: u64) -> Option<(f32, usize)> {
        let probes = probes(&self.solver, self.layout, b)?;
        best_probe(&probes, |a| self.layers.value(a))
    }

    /// (success probability, move in `b`'s orientation) of every legal restricted move.
    pub fn move_values(&self, b: u64) -> Option<Vec<(f32, usize)>> {
        let probes = probes(&self.solver, self.layout, b)?;
        Some(probes.iter().map(|&(m, a)| (a.map_or(1.0, |a| self.layers.value(a)), m)).collect())
    }
}

/// Where a board is in a chain build: the smallest rank s >= `min_rank` such that every tile
/// of rank >= s appears once (the "large" tiles, anchored), with the next goal a twin of s.
pub fn chain_split(b: u64, min_rank: u8) -> Option<u8> {
    let mut count = [0u8; 16];
    for i in 0..16 {
        count[((b >> (4 * i)) & 15) as usize] += 1;
    }
    let top = (1..16).rev().find(|&r| count[r] > 0)? as u8;
    let mut s = None;
    for r in (min_rank..=top).rev() {
        match count[r as usize] {
            0 => {}
            1 => s = Some(r),
            _ => break,
        }
    }
    s
}

/// `b` with its large tiles (see `chain_split`) replaced by the placeholders of a chain table
/// of `layout` and `target`, if `b` fits it in some orientation.
pub fn chain_masked(b: u64, min_rank: u8, layout: u64, target: u8) -> Option<u64> {
    let s = chain_split(b, min_rank)?;
    if s != target {
        return None;
    }
    let cells = (0..16).filter(|&i| (layout >> (4 * i)) & 15 != 0).fold(0u64, |m, i| m | 15 << (4 * i));
    let anchored = (0..16).filter(|&i| (b >> (4 * i)) & 15 >= s as u64).fold(0u64, |m, i| m | 15 << (4 * i));
    let t = (0..8).find(|&t| transform(t, anchored) == cells)?;
    let probe = 0x0123_4567_89ab_cdefu64;
    let inv = (0..8).find(|&u| transform(u, transform(t, probe)) == probe).unwrap();
    Some((b & !anchored) | transform(inv, layout))
}

/// A chain table: built (table mode, fixed) with placeholder big tiles on a shape of cells
/// and target rank t. It serves any board whose large tiles (see `chain_split`, s == t)
/// occupy that shape in some orientation: their values don't matter to the solver, only
/// that they never move and that the small tiles are below t.
pub struct ChainTable {
    pub table: Table,
    /// Nibble mask of the shape's cells, and the target rank.
    cells: u64,
    pub target: u8,
}

impl ChainTable {
    pub fn open(dir: &std::path::Path) -> std::io::Result<Self> {
        let desc = std::fs::read_to_string(dir.join("table"))?;
        let target: u8 = desc.split_whitespace().nth(3).unwrap().parse().unwrap();
        let table = Table::open(dir)?;
        let cells = (0..16).filter(|&i| (table.layout >> (4 * i)) & 15 != 0).fold(0u64, |m, i| m | 15 << (4 * i));
        Ok(ChainTable { table, cells, target })
    }

    /// Every legal restricted move's P(making the target), if `b` fits this table.
    pub fn move_values(&self, b: u64, min_rank: u8) -> Option<Vec<(f32, usize)>> {
        self.table.move_values(self.masked(b, min_rank)?)
    }

    /// `b` with its large tiles replaced by this table's placeholders, if it fits the table.
    fn masked(&self, b: u64, min_rank: u8) -> Option<u64> {
        chain_masked(b, min_rank, self.table.layout, self.target)
    }

    /// (P(making the target), move in `b`'s orientation) if `b` fits this table.
    pub fn suggest(&self, b: u64, min_rank: u8) -> Option<(f32, usize)> {
        let s = chain_split(b, min_rank)?;
        if s != self.target {
            return None;
        }
        let anchored = (0..16).filter(|&i| (b >> (4 * i)) & 15 >= s as u64).fold(0u64, |m, i| m | 15 << (4 * i));
        let t = (0..8).find(|&t| transform(t, anchored) == self.cells)?;
        // The table's placeholders, in b's orientation, replace the actual large tiles.
        let probe = 0x0123_4567_89ab_cdefu64;
        let inv = (0..8).find(|&u| transform(u, transform(t, probe)) == probe).unwrap();
        let masked = (b & !anchored) | transform(inv, self.table.layout);
        self.table.suggest(masked)
    }
}

/// The legal restricted moves in `b` for a table of `layout`, if `b` holds exactly its big
/// tiles in some orientation: (move in `b`'s orientation, afterstate in the table's
/// orientation to look up, or None when the move succeeds outright).
pub fn probes(solver: &Solver, layout: u64, b: u64) -> Option<Vec<(usize, Option<u64>)>> {
    let own = bigs(b, solver.big());
    let t = (0..8).find(|&t| transform(t, own) == layout)?;
    let c = transform(t, b);
    Some((0..4).filter_map(|m| solver.apply(c, sym_move(t, m)).map(|(nb, won)| (m, (!won).then_some(nb)))).collect())
}

/// Best of `probes` given afterstate values (first move wins ties).
pub fn best_probe(probes: &[(usize, Option<u64>)], mut value: impl FnMut(u64) -> f32) -> Option<(f32, usize)> {
    let mut best: Option<(f32, usize)> = None;
    for &(m, a) in probes {
        let p = a.map_or(1.0, &mut value);
        if best.is_none_or(|x| p > x.0) {
            best = Some((p, m));
        }
    }
    best
}

// ---------------------------------------------------------------------------------------
// Online solving of squeezed builds.

/// A squeezed build in board `b`: its largest tiles form a chain top, top-1, ..., b_rank,
/// each present once, with at most one rank t missing (the tile being built; with none
/// missing the build is a partner for the top tile, t = top + 1), and fixing all tiles
/// >= b_rank leaves at most `max_free` cells. Returns (b_rank, t) for the largest such
/// b_rank in min_big..=max_big, and only for targets of at least `min_target`.
pub fn squeeze(b: u64, max_free: usize, min_big: u8, max_big: u8, min_target: u8) -> Option<(u8, u8)> {
    let mut count = [0u8; 16];
    for i in 0..16 {
        count[((b >> (4 * i)) & 15) as usize] += 1;
    }
    let top = (1..16).rev().find(|&r| count[r] > 0)? as u8;
    let mut missing: Option<u8> = None;
    let mut fixed = 0usize;
    for r in (min_big.max(1)..=top).rev() {
        match count[r as usize] {
            1 => fixed += 1,
            0 if missing.is_none() && r < top => {
                missing = Some(r);
                continue;
            }
            _ => break,
        }
        let t = missing.unwrap_or(top + 1);
        if t <= 15 && t >= min_target && r <= max_big && 16 - fixed <= max_free {
            return Some((r, t));
        }
    }
    None
}

/// Per-game online solver for squeezed builds (see `squeeze`).
pub struct Squeezer {
    pub max_free: usize,
    pub min_big: u8,
    pub max_big: u8,
    pub min_target: u8,
    cur: Option<(u64, u8, u8, Solver, Layers)>,
    pub solves: u64,
    pub states: u64,
    pub aborts: u64,
}

/// Online solves give up beyond this many states in one layer.
const SQUEEZE_MAX_LAYER: usize = 4 << 20;

impl Squeezer {
    pub fn new(max_free: usize, min_big: u8, max_big: u8, min_target: u8) -> Self {
        Squeezer { max_free, min_big, max_big, min_target, cur: None, solves: 0, states: 0, aborts: 0 }
    }

    /// (success probability, move) if `b` is squeezed and the build is still possible.
    pub fn suggest(&mut self, b: u64) -> Option<(f32, usize)> {
        let Some((big, target)) = squeeze(b, self.max_free, self.min_big, self.max_big, self.min_target) else {
            self.cur = None;
            return None;
        };
        let key = bigs(b, big);
        let fresh = !matches!(&self.cur, Some((k, bg, t, _, _)) if *k == key && *bg == big && *t == target);
        for attempt in 0..2 {
            if fresh || attempt == 1 {
                let mut solver = Solver::build_to(big, target);
                // Worst case every small tile on the board is junk: a whole 2^big of new
                // spawns, plus a little for the cascade moves.
                solver.max_sum = tile_sum(b) + (1 << big) + 64;
                solver.max_layer = SQUEEZE_MAX_LAYER;
                let t0 = std::time::Instant::now();
                let log = std::env::var_os("SQUEEZE_LOG").is_some();
                if log {
                    eprintln!("squeeze start big {big} target {target} board {b:016x} max_sum {}", solver.max_sum);
                }
                let layers = solver.solve_layers(b, None, log);
                if std::env::var_os("SQUEEZE_LOG").is_some() {
                    eprintln!(
                        "squeeze big {big} target {target} free {} states {} {:.2}s board {b:016x}",
                        16 - (0..16).filter(|&i| (b >> (4 * i)) & 15 >= big as u64).count(),
                        layers.states(),
                        t0.elapsed().as_secs_f64()
                    );
                }
                self.solves += 1;
                self.states += layers.states() as u64;
                self.aborts += layers.aborted as u64;
                self.cur = Some((key, big, target, solver, layers));
            }
            let (_, _, _, solver, layers) = self.cur.as_ref().unwrap();
            let (p, m) = solver.best_from(layers, b);
            if m >= 0 && p > 0.0 {
                return Some((p, m as usize));
            }
            if fresh {
                break;
            }
        }
        None
    }
}
