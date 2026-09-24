//! Whole-board position memory (MEMORY=positions), mirroring engine/positions.py.
//!
//!   CREATE TABLE g2048.positions (board bigint, move tinyint, plays counter, score counter,
//!                                 PRIMARY KEY (board, move))
//!
//! One partition per canonical board, one row per move played from it (0 = up, 1 = right,
//! 2 = down, 3 = left, canonical orientation). A decision reads one partition; at game end
//! every (board, move) played gets plays += 1 and score += points scored from there on.

use crate::canonical::{canonical, transform};
use crate::game::Board;
use crate::memory::connect_session;
use crate::stats::WorkerStats;
use anyhow::Result;
use futures::future::join_all;
use scylla::client::session::Session;
use scylla::statement::prepared::PreparedStatement;
use scylla::value::Counter;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::Semaphore;

/// Storage enum for a move index in game::MOVES order (U, D, L, R): up 0, right 1, down 2, left 3.
pub const MOVE_TO_ENUM: [i8; 4] = [0, 2, 3, 1];

pub fn enum_to_move(e: i8) -> usize {
    MOVE_TO_ENUM.iter().position(|&x| x == e).unwrap_or(0)
}

/// 16 exponents -> signed 64-bit key (4 bits per cell, cell 0 in the top bits, capped at 15).
pub fn encode(cells: &Board) -> i64 {
    cells.iter().fold(0u64, |v, &e| (v << 4) | e.min(15) as u64) as i64
}

/// (key of the canonical board, symmetry that produced it).
pub fn position_key(board: &Board) -> (i64, usize) {
    let (_, sym) = canonical(board);
    (encode(&transform(board, sym)), sym)
}

pub struct Positions {
    session: Session,
    q_read: PreparedStatement,
    q_write: PreparedStatement,
    write_sem: Semaphore,
    stats: Arc<Mutex<WorkerStats>>,
}

impl Positions {
    pub async fn connect(stats: Arc<Mutex<WorkerStats>>) -> Result<Positions> {
        let session = connect_session().await?;
        let q_read = session.prepare("SELECT move, plays, score FROM g2048.positions WHERE board = ?").await?;
        let mut q_write = session
            .prepare("UPDATE g2048.positions SET plays = plays + 1, score = score + ? WHERE board = ? AND move = ?")
            .await?;
        q_write.set_is_idempotent(false);
        Ok(Positions {
            session,
            q_read,
            q_write,
            write_sem: Semaphore::new(crate::memory::env("WRITE_CONCURRENCY", "128").parse().unwrap_or(128)),
            stats,
        })
    }

    /// {canonical move index: (plays, summed score)} recorded for a board; empty if unseen or on error.
    pub async fn read(&self, key: i64) -> HashMap<usize, (i64, i64)> {
        let t = Instant::now();
        let res = self.session.execute_unpaged(&self.q_read, (key,)).await;
        self.stats.lock().unwrap().read(t.elapsed().as_secs_f64(), res.is_ok());
        let mut out = HashMap::new();
        if let Ok(Ok(rows)) = res.map(|r| r.into_rows_result()) {
            if let Ok(iter) = rows.rows::<(i8, Option<Counter>, Option<Counter>)>() {
                for (mv, plays, score) in iter.flatten() {
                    let p = plays.map_or(0, |c| c.0);
                    if p > 0 {
                        out.insert(enum_to_move(mv), (p, score.map_or(0, |c| c.0)));
                    }
                }
            }
        }
        out
    }

    /// Game over: plays += 1, score += points scored after each (board, canonical move) played.
    /// Concurrent individual counter updates; failures are counted and dropped, never retried.
    pub async fn record_game(&self, trajectory: &[(i64, usize, u64)], final_score: u64) {
        join_all(trajectory.iter().map(|&(key, cm, before)| async move {
            let _permit = self.write_sem.acquire().await.unwrap();
            let t = Instant::now();
            let future = Counter((final_score - before) as i64);
            let res = self.session.execute_unpaged(&self.q_write, (future, key, MOVE_TO_ENUM[cm])).await;
            self.stats.lock().unwrap().write(t.elapsed().as_secs_f64(), res.is_ok());
        }))
        .await;
    }
}
