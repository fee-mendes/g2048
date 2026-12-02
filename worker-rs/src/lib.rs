//! 2048 decision-loop game worker. The pure parts (rules, symmetries, patterns,
//! policy, stats) mirror the Python implementation and are checked against it by
//! tests/parity.rs; `memory` and `worker` hold the ScyllaDB and IPC plumbing.

pub mod canonical;
pub mod game;
pub mod memory;
pub mod ntuple;
pub mod policy;
pub mod positions;
pub mod search;
pub mod stats;
pub mod worker;
pub mod xue;
pub mod endgame;
pub mod endgame_db;
pub mod ntuple_db;
pub mod imitation;
