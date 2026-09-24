//! ScyllaDB-backed n-tuple weights, mirroring loop/memory.py.
//!
//! Reads: one single-row, token-aware SELECT per distinct pattern, all concurrent.
//! Writes: increments are collected per pattern and flushed every FLUSH_MS as one
//! counter UPDATE per pattern carrying the averaged step (see policy::flush_step).
//! Counter updates are not idempotent, so failed writes are counted and dropped.
//!
//! With WEIGHT_TTL_MS > 0 (needed for 2-ply search, ~600 patterns per decision),
//! weights are cached per worker: a pattern missing or older than the TTL is re-read
//! from ScyllaDB (all of a decision's misses concurrently), and flushed increments
//! are applied to the cache too, so the worker always sees its own learning. The TTL
//! bounds how stale *other* workers' updates can look.

use crate::ntuple::Feature;
use crate::policy::flush_step;
use crate::stats::Latency;
use anyhow::Result;
use async_trait::async_trait;
use futures::future::join_all;
use scylla::client::execution_profile::ExecutionProfile;
use scylla::client::PoolSize;
use scylla::client::session::Session;
use scylla::client::session_builder::SessionBuilder;
use scylla::errors::TranslationError;
use scylla::policies::address_translator::{AddressTranslator, UntranslatedPeer};
use scylla::policies::load_balancing::DefaultPolicy;
use scylla::policies::retry::FallthroughRetryPolicy;
use scylla::statement::prepared::PreparedStatement;
use scylla::statement::Consistency;
use scylla::value::Counter;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

/// Single local node in Docker Desktop: the node advertises its container IP, which the
/// host can't reach, so send everything to the contact point (same as the Python worker).
struct ToContactPoint(std::net::IpAddr);

#[async_trait]
impl AddressTranslator for ToContactPoint {
    async fn translate_address(&self, peer: &UntranslatedPeer) -> Result<SocketAddr, TranslationError> {
        Ok(SocketAddr::new(self.0, peer.untranslated_address().port()))
    }
}

pub(crate) fn env(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

fn consistency(name: &str) -> Consistency {
    match name {
        "ONE" => Consistency::One,
        "QUORUM" => Consistency::Quorum,
        "LOCAL_QUORUM" => Consistency::LocalQuorum,
        "ALL" => Consistency::All,
        _ => Consistency::LocalOne,
    }
}

/// Cached weight of a pattern: None = no row in ScyllaDB yet.
type CacheEntry = (Option<i64>, Instant);

/// A ScyllaDB session configured from the environment (same variables as the Python runner).
pub async fn connect_session() -> Result<Session> {
    let hosts: Vec<String> = env("SCYLLA_HOSTS", "127.0.0.1").split(',').map(|h| h.trim().to_string()).collect();
    let mut policy = DefaultPolicy::builder().token_aware(true);
    if let Ok(dc) = std::env::var("SCYLLA_DC") {
        policy = policy.prefer_datacenter(dc);
    }
    let profile = ExecutionProfile::builder()
        .load_balancing_policy(policy.build())
        .consistency(consistency(&env("SCYLLA_CL", "LOCAL_ONE")))
        .retry_policy(Arc::new(FallthroughRetryPolicy))
        .request_timeout(Some(Duration::from_secs(5)))
        .build();
    // Connections per shard: 1 is ScyllaDB's recommendation; more lets one client keep
    // more requests in flight per core when pushing throughput.
    let per_shard: usize = env("SCYLLA_CONNECTIONS_PER_SHARD", "1").parse().unwrap_or(1).max(1);
    let mut b = SessionBuilder::new()
        .known_nodes(hosts.iter().map(|h| if h.contains(':') { h.clone() } else { format!("{h}:9042") }))
        .default_execution_profile_handle(profile.into_handle())
        .pool_size(PoolSize::PerShard(NonZeroUsize::new(per_shard).unwrap()));
    if hosts.len() == 1 && (hosts[0] == "127.0.0.1" || hosts[0] == "localhost") {
        b = b.address_translator(Arc::new(ToContactPoint("127.0.0.1".parse()?)));
    }
    if let (Ok(u), Ok(p)) = (std::env::var("SCYLLA_USER"), std::env::var("SCYLLA_PASSWORD")) {
        b = b.user(u, p);
    }
    Ok(b.build().await?)
}

pub struct Memory {
    session: Session,
    cache: Mutex<HashMap<Feature, CacheEntry>>,
    ttl: Duration,
    q_read: PreparedStatement,
    q_write: PreparedStatement,
    pending: Mutex<HashMap<Feature, (i64, u32)>>,
    writers: u32,
    learn_cap: u32,
    write_sem: Semaphore,
    lat: Arc<Latency>,
}

impl Memory {
    pub async fn connect(lat: Arc<Latency>, writers: u32) -> Result<Memory> {
        let session = connect_session().await?;
        // The schema is created by the Python main process before workers start.
        let q_read = session.prepare("SELECT weight FROM g2048.ntuple WHERE tuple = ? AND pattern = ?").await?;
        let mut q_write =
            session.prepare("UPDATE g2048.ntuple SET weight = weight + ? WHERE tuple = ? AND pattern = ?").await?;
        q_write.set_is_idempotent(false);
        Ok(Memory {
            session,
            cache: Mutex::new(HashMap::new()),
            ttl: Duration::from_millis(env("WEIGHT_TTL_MS", "1000").parse().unwrap_or(1000)),
            q_read,
            q_write,
            pending: Mutex::new(HashMap::new()),
            writers: writers.max(1),
            learn_cap: env("LEARN_CAP", "16").parse().unwrap_or(16).max(1),
            write_sem: Semaphore::new(env("WRITE_CONCURRENCY", "128").parse().unwrap_or(128)),
            lat,
        })
    }

    /// Stored weight of one pattern: Ok(None) if the row doesn't exist.
    async fn read(&self, f: Feature) -> Result<Option<i64>> {
        let t = Instant::now();
        let res = self.session.execute_unpaged(&self.q_read, f).await;
        self.lat.read(t.elapsed().as_secs_f64(), res.is_ok());
        let row = res?.into_rows_result()?.maybe_first_row::<(Option<Counter>,)>()?;
        Ok(row.and_then(|(c,)| c).map(|c| c.0))
    }

    /// {pattern: weight} for the rows that exist; failed reads count as missing.
    /// Without a cache (WEIGHT_TTL_MS=0) every pattern is read from ScyllaDB.
    pub async fn read_weights(&self, features: &[Feature]) -> HashMap<Feature, i64> {
        if self.ttl.is_zero() {
            let res = join_all(features.iter().map(|&f| async move { (f, self.read(f).await) })).await;
            return res.into_iter().filter_map(|(f, r)| r.ok().flatten().map(|w| (f, w))).collect();
        }
        let now = Instant::now();
        let mut out = HashMap::with_capacity(features.len());
        let mut misses = Vec::new();
        {
            let cache = self.cache.lock().unwrap();
            for &f in features {
                match cache.get(&f) {
                    Some((w, at)) if now.duration_since(*at) < self.ttl => {
                        if let Some(w) = w {
                            out.insert(f, *w);
                        }
                    }
                    _ => misses.push(f),
                }
            }
        }
        let res = join_all(misses.iter().map(|&f| async move { (f, self.read(f).await) })).await;
        let mut cache = self.cache.lock().unwrap();
        for (f, r) in res {
            if let Ok(w) = r {
                cache.insert(f, (w, now));
                if let Some(w) = w {
                    out.insert(f, w);
                }
            }
        }
        out
    }

    pub fn cache_len(&self) -> usize {
        self.cache.lock().unwrap().len()
    }

    /// Queue counter increments for the next flush.
    pub fn add(&self, increments: HashMap<Feature, i64>) {
        let mut p = self.pending.lock().unwrap();
        for (f, d) in increments {
            let e = p.entry(f).or_insert((0, 0));
            e.0 += d;
            e.1 += 1;
        }
    }

    pub fn drop_pending(&self) {
        self.pending.lock().unwrap().clear();
        self.cache.lock().unwrap().clear();
    }

    /// Every FLUSH_MS, write one averaged increment per pattern touched since the last flush.
    pub async fn flusher(self: Arc<Self>) {
        let every = Duration::from_millis(env("FLUSH_MS", "100").parse().unwrap_or(100));
        loop {
            tokio::time::sleep(every).await;
            let batch = std::mem::take(&mut *self.pending.lock().unwrap());
            let steps: Vec<(Feature, i64)> = batch
                .into_iter()
                .filter_map(|(f, (total, n))| {
                    let step = flush_step(total, n, self.writers, self.learn_cap);
                    (step != 0).then_some((f, step))
                })
                .collect();
            if !self.ttl.is_zero() {
                // Read-your-writes: apply our own steps to the cache right away.
                let mut cache = self.cache.lock().unwrap();
                for (f, step) in &steps {
                    if let Some((w, _)) = cache.get_mut(f) {
                        *w = Some(w.unwrap_or(0) + step);
                    }
                }
            }
            join_all(steps.into_iter().map(|(f, step)| self.write(f, step))).await;
        }
    }

    async fn write(&self, (t, p): Feature, step: i64) {
        let _permit = self.write_sem.acquire().await.unwrap();
        let start = Instant::now();
        let res = self.session.execute_unpaged(&self.q_write, (Counter(step), t, p)).await;
        self.lat.write(start.elapsed().as_secs_f64(), res.is_ok());
    }
}
