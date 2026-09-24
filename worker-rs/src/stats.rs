//! Per-worker counters since the last flush, in the JSON shape loop/metrics.py's
//! Aggregator expects (log-spaced latency buckets from 10 us, 20% apart, 80 of them).

use crate::policy::Path;
use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};

pub const LAT_N: usize = 80;
const LAT_MIN: f64 = 10e-6;

pub fn lat_index(seconds: f64) -> usize {
    if seconds <= LAT_MIN {
        return 0;
    }
    (((seconds / LAT_MIN).ln() / 1.2f64.ln()) as usize + 1).min(LAT_N - 1)
}

/// ScyllaDB request latencies since the last flush: lock-free (one atomic per bucket),
/// because every read and write records one, from all runtime threads at once.
pub struct Latency {
    reads: [AtomicU64; LAT_N],
    writes: [AtomicU64; LAT_N],
    read_errors: AtomicU64,
    write_errors: AtomicU64,
}

impl Default for Latency {
    fn default() -> Self {
        Latency {
            reads: std::array::from_fn(|_| AtomicU64::new(0)),
            writes: std::array::from_fn(|_| AtomicU64::new(0)),
            read_errors: AtomicU64::new(0),
            write_errors: AtomicU64::new(0),
        }
    }
}

impl Latency {
    pub fn read(&self, seconds: f64, ok: bool) {
        self.reads[lat_index(seconds)].fetch_add(1, Ordering::Relaxed);
        if !ok {
            self.read_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn write(&self, seconds: f64, ok: bool) {
        self.writes[lat_index(seconds)].fetch_add(1, Ordering::Relaxed);
        if !ok {
            self.write_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn take(buckets: &[AtomicU64; LAT_N]) -> Vec<u64> {
        buckets.iter().map(|b| b.swap(0, Ordering::Relaxed)).collect()
    }
}

/// Decisions and finished games since the last flush (far less frequent than requests).
pub struct WorkerStats {
    dec: [u64; 4],
    games: Vec<(u64, u64)>,
    turn_hits: [u64; 13],
    turn_total: [u64; 13],
}

impl Default for WorkerStats {
    fn default() -> Self {
        WorkerStats {
            dec: [0; 4],
            games: Vec::new(),
            turn_hits: [0; 13],
            turn_total: [0; 13],
        }
    }
}

impl WorkerStats {
    pub fn decision(&mut self, path: Path, turn: u32) {
        self.dec[path as usize] += 1;
        let b = (turn as usize / 50).min(12);
        self.turn_total[b] += 1;
        if path == Path::Memory {
            self.turn_hits[b] += 1;
        }
    }

    pub fn game_done(&mut self, score: u64, max_tile: u64) {
        self.games.push((score, max_tile));
    }

    /// JSON fields of a "stats" reply; resets the counters (and the latency buckets).
    pub fn flush(&mut self, lat: &Latency) -> Map<String, Value> {
        let s = std::mem::take(self);
        let paths = [Path::Memory, Path::Explore, Path::Laya, Path::Fallback];
        let dec: Map<String, Value> =
            paths.iter().map(|p| (p.name().to_string(), json!(s.dec[*p as usize]))).collect();
        let buckets = |a: &[u64; 13]| -> Map<String, Value> {
            a.iter().enumerate().filter(|(_, &n)| n > 0).map(|(i, n)| (i.to_string(), json!(n))).collect()
        };
        let mut m = Map::new();
        m.insert("dec".into(), Value::Object(dec));
        m.insert("reads".into(), json!(Latency::take(&lat.reads)));
        m.insert("writes".into(), json!(Latency::take(&lat.writes)));
        m.insert("read_errors".into(), json!(lat.read_errors.swap(0, Ordering::Relaxed)));
        m.insert("write_errors".into(), json!(lat.write_errors.swap(0, Ordering::Relaxed)));
        m.insert("games".into(), json!(s.games));
        m.insert("turn_hits".into(), Value::Object(buckets(&s.turn_hits)));
        m.insert("turn_total".into(), Value::Object(buckets(&s.turn_total)));
        m
    }
}
