//! Move selection and TD learning, mirroring loop/policy.py and loop/memory.py::flush_steps.
//! Rounding is half-to-even, like Python's round().

use crate::ntuple::Feature;
use rand::Rng;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct Config {
    pub epsilon: f64,
    pub min_coverage: f64,
    pub alpha: f64,
    pub scale: i64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Path {
    Memory,
    Explore,
    Laya,
    Fallback,
}

impl Path {
    pub fn name(self) -> &'static str {
        match self {
            Path::Memory => "memory",
            Path::Explore => "explore",
            Path::Laya => "laya",
            Path::Fallback => "fallback",
        }
    }
}

#[derive(Clone, Copy)]
pub struct Opt {
    pub mv: usize,
    pub gain: u32,
    pub value: f64,
    pub coverage: f64,
}

impl Opt {
    pub fn total(&self) -> f64 {
        self.gain as f64 + self.value
    }
}

/// V(board) = sum of its patterns' weights (missing patterns weigh 0) / scale.
pub fn value(features: &[Feature], weights: &HashMap<Feature, i64>, scale: i64) -> f64 {
    features.iter().map(|f| *weights.get(f).unwrap_or(&0)).sum::<i64>() as f64 / scale as f64
}

pub fn coverage(features: &[Feature], weights: &HashMap<Feature, i64>) -> f64 {
    features.iter().filter(|f| weights.contains_key(f)).count() as f64 / features.len() as f64
}

/// (index into options, path); None means ask the decider (Laya).
pub fn choose(options: &[Opt], rng: &mut impl Rng, cfg: &Config) -> (Option<usize>, Path) {
    let max_cov = options.iter().map(|o| o.coverage).fold(0.0, f64::max);
    if max_cov < cfg.min_coverage {
        return (None, Path::Laya);
    }
    if cfg.epsilon > 0.0 && rng.gen::<f64>() < cfg.epsilon {
        return (Some(rng.gen_range(0..options.len())), Path::Explore);
    }
    let mut best = 0;
    for (i, o) in options.iter().enumerate() {
        if o.total() > options[best].total() {
            best = i;
        }
    }
    (Some(best), Path::Memory)
}

/// Counter increments moving V(features) toward target (one step per pattern occurrence).
pub fn td_increments(features: &[Feature], old: f64, target: f64, n_features: usize, cfg: &Config) -> HashMap<Feature, i64> {
    let step = (cfg.alpha / n_features as f64 * (target - old) * cfg.scale as f64).round_ties_even() as i64;
    let mut inc = HashMap::new();
    if step == 0 {
        return inc;
    }
    for f in features {
        *inc.entry(*f).or_insert(0) += step;
    }
    inc
}

/// Averaged increment per pattern, divided by min(writers, local touches), counted
/// min(touches, cap) times (see loop/memory.py::flush_steps for why).
pub fn flush_step(total: i64, n: u32, writers: u32, cap: u32) -> i64 {
    (total as f64 / (n as u64 * writers.min(n) as u64) as f64 * n.min(cap) as f64).round_ties_even() as i64
}
