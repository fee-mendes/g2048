//! Per-worker counters since the last flush, in the JSON shape loop/metrics.py's
//! Aggregator expects (log-spaced latency buckets from 10 us, 20% apart, 80 of them).

use crate::policy::Path;
use serde_json::{json, Map, Value};

pub const LAT_N: usize = 80;
const LAT_MIN: f64 = 10e-6;

pub fn lat_index(seconds: f64) -> usize {
    if seconds <= LAT_MIN {
        return 0;
    }
    (((seconds / LAT_MIN).ln() / 1.2f64.ln()) as usize + 1).min(LAT_N - 1)
}

pub struct WorkerStats {
    dec: [u64; 4],
    reads: [u64; LAT_N],
    writes: [u64; LAT_N],
    pub read_errors: u64,
    pub write_errors: u64,
    games: Vec<(u64, u64)>,
    turn_hits: [u64; 13],
    turn_total: [u64; 13],
}

impl Default for WorkerStats {
    fn default() -> Self {
        WorkerStats {
            dec: [0; 4],
            reads: [0; LAT_N],
            writes: [0; LAT_N],
            read_errors: 0,
            write_errors: 0,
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
        if matches!(path, Path::Memory | Path::Explore) {
            self.turn_hits[b] += 1;
        }
    }

    pub fn read(&mut self, seconds: f64, ok: bool) {
        self.reads[lat_index(seconds)] += 1;
        if !ok {
            self.read_errors += 1;
        }
    }

    pub fn write(&mut self, seconds: f64, ok: bool) {
        self.writes[lat_index(seconds)] += 1;
        if !ok {
            self.write_errors += 1;
        }
    }

    pub fn game_done(&mut self, score: u64, max_tile: u64) {
        self.games.push((score, max_tile));
    }

    /// JSON fields of a "stats" reply; resets the counters.
    pub fn flush(&mut self) -> Map<String, Value> {
        let s = std::mem::take(self);
        let paths = [Path::Memory, Path::Explore, Path::Laya, Path::Fallback];
        let dec: Map<String, Value> =
            paths.iter().map(|p| (p.name().to_string(), json!(s.dec[*p as usize]))).collect();
        let buckets = |a: &[u64; 13]| -> Map<String, Value> {
            a.iter().enumerate().filter(|(_, &n)| n > 0).map(|(i, n)| (i.to_string(), json!(n))).collect()
        };
        let mut m = Map::new();
        m.insert("dec".into(), Value::Object(dec));
        m.insert("reads".into(), json!(s.reads.to_vec()));
        m.insert("writes".into(), json!(s.writes.to_vec()));
        m.insert("read_errors".into(), json!(s.read_errors));
        m.insert("write_errors".into(), json!(s.write_errors));
        m.insert("games".into(), json!(s.games));
        m.insert("turn_hits".into(), Value::Object(buckets(&s.turn_hits)));
        m.insert("turn_total".into(), Value::Object(buckets(&s.turn_total)));
        m
    }
}
