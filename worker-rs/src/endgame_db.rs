//! Solved endgame tables (src/endgame.rs) served from ScyllaDB, so any game worker can play
//! them without a local copy of the files (1.6 TB for the semi-free L11 table).
//!
//! Only compact tables (`<k>.kp` packed keys + `<k>.v16` values, sorted per layer) are
//! supported. Each layer is cut into blocks of BLOCK consecutive keys, one row per block,
//! PART_BLOCKS rows per partition (~16 MB). A lookup is one single-row read: the partition
//! comes from a fence list (first key of every partition, read once at startup), the row
//! from the clustering slice `first <= key ORDER BY first DESC LIMIT 1`, and the key from a
//! binary search inside the block, exactly as in the files.
//!
//! macroxue's lookup tables (`tuple_moves.*`, src/xue.rs) are stored one row per chunk of
//! 512 entries, as in their files, and fetched by the player on first use.

use crate::endgame::{best_probe, chain_masked, probes, tile_sum, Packing, Solver, Table};
use crate::stats::{lat_index, LAT_N};
use crate::xue::ChunkSource;
use anyhow::{bail, Context, Result};
use futures::future::join_all;
use futures::{StreamExt, TryStreamExt};
use scylla::client::session::Session;
use scylla::statement::prepared::PreparedStatement;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Keys per row: 6 KB of keys + 2 KB of values for 12 free cells.
pub const BLOCK: usize = 1024;
/// Rows per partition.
pub const PART_BLOCKS: usize = 2048;

pub const KEYSPACE: &str = "g2048_endgame";

fn schema(rf: u32) -> Vec<String> {
    vec![
        format!(
            "CREATE KEYSPACE IF NOT EXISTS {KEYSPACE} WITH replication = \
             {{'class': 'NetworkTopologyStrategy', 'replication_factor': {rf}}}"
        ),
        // One row per table: its `table` file, layer base and sizes, packing layout.
        // Workers only use tables with `complete` set (written last by the loader).
        format!(
            "CREATE TABLE IF NOT EXISTS {KEYSPACE}.tables (layout bigint PRIMARY KEY, descr text, \
             base int, counts list<bigint>, packing bigint, complete boolean)"
        ),
        // Fences: first packed key of every partition of every layer.
        format!(
            "CREATE TABLE IF NOT EXISTS {KEYSPACE}.parts (layout bigint, layer int, part int, \
             first bigint, PRIMARY KEY ((layout), layer, part))"
        ),
        format!(
            "CREATE TABLE IF NOT EXISTS {KEYSPACE}.blocks (layout bigint, layer int, part int, \
             first bigint, keys blob, vals blob, PRIMARY KEY ((layout, layer, part), first)) \
             WITH CLUSTERING ORDER BY (first DESC) \
             AND compaction = {{'class': 'IncrementalCompactionStrategy'}} \
             AND compression = {{'sstable_compression': 'LZ4Compressor', 'chunk_length_in_kb': 16}}"
        ),
        // n-tuple networks (src/ntuple_db.rs): one row per weight.
        format!(
            "CREATE TABLE IF NOT EXISTS {KEYSPACE}.ntuple_nets (name text PRIMARY KEY, tuples text, \
             weights bigint, complete boolean)"
        ),
        format!(
            "CREATE TABLE IF NOT EXISTS {KEYSPACE}.ntuple_weights (net text, tuple tinyint, pattern int, \
             weight float, PRIMARY KEY ((net, tuple, pattern)))"
        ),
        format!(
            "CREATE TABLE IF NOT EXISTS {KEYSPACE}.tuple_files (file text PRIMARY KEY, size bigint, \
             chunks bigint, complete boolean)"
        ),
        // One row per stored chunk: TUPLE_CHUNK u16 entries, little-endian.
        format!(
            "CREATE TABLE IF NOT EXISTS {KEYSPACE}.tuple_chunks (file text, chunk int, vals blob, \
             PRIMARY KEY ((file, chunk))) \
             WITH compaction = {{'class': 'IncrementalCompactionStrategy'}}"
        ),
    ]
}

pub async fn create_schema(session: &Session) -> Result<()> {
    let rf: u32 = crate::memory::env("SCYLLA_RF", "1").parse().unwrap_or(1);
    for q in schema(rf) {
        session.query_unpaged(q, &[]).await?;
    }
    session.await_schema_agreement().await?;
    Ok(())
}

fn read_meta(dir: &Path) -> Result<(String, u32, Vec<usize>, Packing)> {
    let descr = std::fs::read_to_string(dir.join("table")).context("table")?;
    let meta = std::fs::read_to_string(dir.join("meta")).context("meta")?;
    let mut it = meta.split_whitespace().map(|x| x.parse::<usize>().unwrap());
    let base = it.next().context("empty meta")? as u32;
    let counts: Vec<usize> = it.collect();
    let packing = std::fs::read_to_string(dir.join("packing")).context("only compact tables can be loaded")?;
    let packing = Packing::new(u64::from_str_radix(packing.trim(), 16)?);
    Ok((descr.trim().to_string(), base, counts, packing))
}

fn map(path: &Path) -> Result<Option<memmap2::Mmap>> {
    let f = std::fs::File::open(path).with_context(|| path.display().to_string())?;
    if f.metadata()?.len() == 0 {
        return Ok(None);
    }
    let m = unsafe { memmap2::Mmap::map(&f)? };
    m.advise(memmap2::Advice::Sequential)?;
    Ok(Some(m))
}

fn key_at(keys: &[u8], rec: usize, i: usize) -> u64 {
    let mut x = [0u8; 8];
    x[..rec].copy_from_slice(&keys[i * rec..(i + 1) * rec]);
    u64::from_le_bytes(x)
}

/// A table's key in ScyllaDB: its layout, plus for chain tables (target > 0; see
/// endgame::ChainTable) the target rank in the top nibble, which is a free cell of every
/// chain shape, so tables of one shape with different targets don't collide.
fn table_key(descr: &str) -> Result<u64> {
    let (layout, _) = Table::describe(descr);
    let target: u64 = descr.split_whitespace().nth(3).context("table target")?.parse()?;
    if target == 0 {
        return Ok(layout);
    }
    if layout >> 60 != 0 {
        bail!("chain table layout {layout:016x} uses cell 15; can't key it by target");
    }
    Ok(layout | target << 60)
}

/// Load the compact table in `dir`, layers `from_layer..` (to resume an interrupted load),
/// with at most `concurrency` inserts in flight.
pub async fn load(session: &Session, dir: &Path, from_layer: usize, concurrency: usize) -> Result<()> {
    create_schema(session).await?;
    let (descr, base, counts, packing) = read_meta(dir)?;
    let layout = table_key(&descr)? as i64;
    let rec = packing.rec();
    session
        .query_unpaged(
            format!(
                "INSERT INTO {KEYSPACE}.tables (layout, descr, base, counts, packing, complete) \
                 VALUES (?, ?, ?, ?, ?, false)"
            ),
            (layout, &descr, base as i32, counts.iter().map(|&c| c as i64).collect::<Vec<_>>(), packing.layout() as i64),
        )
        .await?;
    let mut q_block = session
        .prepare(format!(
            "INSERT INTO {KEYSPACE}.blocks (layout, layer, part, first, keys, vals) VALUES (?, ?, ?, ?, ?, ?)"
        ))
        .await?;
    q_block.set_is_idempotent(true);
    let mut q_part =
        session.prepare(format!("INSERT INTO {KEYSPACE}.parts (layout, layer, part, first) VALUES (?, ?, ?, ?)")).await?;
    q_part.set_is_idempotent(true);

    let total: usize = counts[from_layer.min(counts.len())..].iter().sum();
    let (t0, mut done) = (Instant::now(), 0usize);
    for (k, &n) in counts.iter().enumerate().skip(from_layer) {
        let lt = Instant::now();
        let (Some(kp), Some(v16)) = (map(&dir.join(format!("{k}.kp")))?, map(&dir.join(format!("{k}.v16")))?) else {
            continue;
        };
        if kp.len() != n * rec || v16.len() != n * 2 {
            bail!("layer {k}: {} key bytes, {} value bytes for {n} keys", kp.len(), v16.len());
        }
        let blocks = n.div_ceil(BLOCK);
        let (kp, v16) = (&kp, &v16);
        let q_block = &q_block;
        futures::stream::iter(0..blocks)
            .map(|j| async move {
                let (lo, hi) = (j * BLOCK, ((j + 1) * BLOCK).min(n));
                let first = key_at(kp, rec, lo) as i64;
                let keys = &kp[lo * rec..hi * rec];
                let vals = &v16[lo * 2..hi * 2];
                let values = (layout, k as i32, (j / PART_BLOCKS) as i32, first, keys, vals);
                let mut tries = 0;
                loop {
                    match session.execute_unpaged(q_block, values).await {
                        Ok(_) => return Ok(()),
                        Err(e) if tries < 8 => {
                            tries += 1;
                            eprintln!("layer {k} block {j}: {e}; retrying");
                            tokio::time::sleep(Duration::from_millis(200 << tries)).await;
                        }
                        Err(e) => return Err(anyhow::Error::from(e).context(format!("layer {k} block {j}"))),
                    }
                }
            })
            .buffer_unordered(concurrency)
            .try_collect::<()>()
            .await?;
        // Fences after the blocks: a layer is readable once its fences exist.
        for p in 0..blocks.div_ceil(PART_BLOCKS) {
            let first = key_at(kp, rec, p * PART_BLOCKS * BLOCK) as i64;
            session.execute_unpaged(&q_part, (layout, k as i32, p as i32, first)).await?;
        }
        done += n;
        let secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "layer {k}: {n} keys in {:.1}s; {:.1}% of {total} keys, {:.2} M keys/s, eta {:.0} min",
            lt.elapsed().as_secs_f64(),
            100.0 * done as f64 / total as f64,
            done as f64 / secs / 1e6,
            (total - done) as f64 / (done as f64 / secs) / 60.0
        );
    }
    session
        .query_unpaged(format!("UPDATE {KEYSPACE}.tables SET complete = true WHERE layout = ?"), (layout,))
        .await?;
    Ok(())
}

/// Check `samples` random keys of the table in `dir` (spread over its layers by size)
/// against ScyllaDB, plus a neighbour of each (in the table or not). Returns mismatches.
pub async fn verify(db: &EndgameDb, dir: &Path, samples: usize) -> Result<usize> {
    use rand::{Rng, SeedableRng};
    let (descr, _, counts, packing) = read_meta(dir)?;
    let key = table_key(&descr)?;
    let t = db.tables.iter().find(|t| t.key == key).context("table not complete in ScyllaDB")?;
    let rec = packing.rec();
    let total: usize = counts.iter().sum();
    let mut rng = rand::rngs::SmallRng::seed_from_u64(1);
    let local = crate::endgame::Layers::open(dir)?;
    let (mut bad, mut found) = (0, 0);
    for _ in 0..samples {
        let mut i = rng.gen_range(0..total);
        let k = counts.iter().position(|&c| i < c || { i -= c; false }).unwrap();
        let (kp, v16) = (map(&dir.join(format!("{k}.kp")))?.unwrap(), map(&dir.join(format!("{k}.v16")))?.unwrap());
        let p = key_at(&kp, rec, i);
        let want = u16::from_le_bytes([v16[2 * i], v16[2 * i + 1]]) as f32 / 65535.0;
        let a = packing.unpack(p);
        let got = db.value(t, a).await?;
        if got != want {
            bad += 1;
            eprintln!("layer {k} key {p:012x}: ScyllaDB {got}, file {want}");
        }
        // A neighbouring board (one free cell's rank + 1, usually in another layer), found in
        // the table or not: ScyllaDB must agree with the local files.
        let q = packing.unpack(p + 1);
        let (got, want) = (db.value(t, q).await?, local.value(q));
        if got != want {
            bad += 1;
            eprintln!("neighbour {q:016x}: ScyllaDB {got}, files {want}");
        }
        found += (want > 0.0) as usize;
    }
    eprintln!("{found} of {samples} neighbours were in the table");
    Ok(bad)
}

/// Entries per chunk of a macroxue table file (xue.rs CHUNK) and the file's page size.
const TUPLE_CHUNK: usize = 512;
const TUPLE_PAGE: usize = 4096;

/// Load a macroxue table file (`tuple_moves.10a` / `.11b`, the C++ `Array` format).
pub async fn load_tuples(session: &Session, path: &Path, concurrency: usize) -> Result<()> {
    create_schema(session).await?;
    let file = path.file_name().context("file name")?.to_string_lossy().to_string();
    let m = map(path)?.context("empty file")?;
    let hdr: Vec<u64> = (0..4).map(|i| u64::from_le_bytes(m[i * 8..i * 8 + 8].try_into().unwrap())).collect();
    let (size, nc, used) = (hdr[1] as usize, hdr[2] as usize, hdr[3] as usize);
    if hdr[0] != 2 || nc != size.div_ceil(TUPLE_CHUNK) {
        bail!("{}: bad header {hdr:?}", path.display());
    }
    let bitmap = &m[TUPLE_PAGE..];
    let data_at = TUPLE_PAGE + nc.div_ceil(8).div_ceil(TUPLE_PAGE) * TUPLE_PAGE;
    if m.len() != data_at + used * TUPLE_CHUNK * 2 {
        bail!("{}: {} bytes for {used} chunks", path.display(), m.len());
    }
    session
        .query_unpaged(
            format!("INSERT INTO {KEYSPACE}.tuple_files (file, size, chunks, complete) VALUES (?, ?, ?, false)"),
            (&file, size as i64, used as i64),
        )
        .await?;
    let mut q = session
        .prepare(format!("INSERT INTO {KEYSPACE}.tuple_chunks (file, chunk, vals) VALUES (?, ?, ?)"))
        .await?;
    q.set_is_idempotent(true);
    let present: Vec<usize> = (0..nc).filter(|i| bitmap[i / 8] & (1 << (i % 8)) != 0).collect();
    let (t0, q, file, m) = (Instant::now(), &q, &file, &m);
    futures::stream::iter(present.iter().enumerate())
        .map(|(j, &c)| async move {
            let vals = &m[data_at + j * TUPLE_CHUNK * 2..data_at + (j + 1) * TUPLE_CHUNK * 2];
            let mut tries = 0;
            loop {
                match session.execute_unpaged(q, (file, c as i32, vals)).await {
                    Ok(_) => return Ok(()),
                    Err(e) if tries < 8 => {
                        tries += 1;
                        eprintln!("{file} chunk {c}: {e}; retrying");
                        tokio::time::sleep(Duration::from_millis(200 << tries)).await;
                    }
                    Err(e) => return Err(anyhow::Error::from(e).context(format!("{file} chunk {c}"))),
                }
            }
        })
        .buffer_unordered(concurrency)
        .try_collect::<()>()
        .await?;
    session
        .query_unpaged(format!("UPDATE {KEYSPACE}.tuple_files SET complete = true WHERE file = ?"), (file,))
        .await?;
    eprintln!("{file}: {used} chunks in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// Read counters for one kind of lookup: totals, plus a latency histogram (stats.rs
/// buckets) that a dashboard drains once per second.
pub struct ReadStats {
    pub reads: AtomicU64,
    pub read_us: AtomicU64,
    pub errors: AtomicU64,
    /// Entries asked for but not stored (left to the search).
    pub misses: AtomicU64,
    hist: [AtomicU64; LAT_N],
}

impl Default for ReadStats {
    fn default() -> Self {
        ReadStats {
            reads: AtomicU64::new(0),
            read_us: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            hist: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

impl ReadStats {
    pub fn record<T, E>(&self, start: Instant, res: &std::result::Result<T, E>) {
        let secs = start.elapsed().as_secs_f64();
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.read_us.fetch_add((secs * 1e6) as u64, Ordering::Relaxed);
        self.hist[lat_index(secs)].fetch_add(1, Ordering::Relaxed);
        if res.is_err() {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Latency histogram since the last call.
    pub fn take_hist(&self) -> Vec<u64> {
        self.hist.iter().map(|b| b.swap(0, Ordering::Relaxed)).collect()
    }

    pub fn summary(&self) -> String {
        let n = self.reads.load(Ordering::Relaxed);
        format!(
            "{n} reads, mean {:.0} us, {} errors",
            self.read_us.load(Ordering::Relaxed) as f64 / n.max(1) as f64,
            self.errors.load(Ordering::Relaxed)
        )
    }
}

/// Chunks of one macroxue table file, read from ScyllaDB by game threads (blocking).
struct TupleSource {
    session: Arc<Session>,
    q: PreparedStatement,
    file: String,
    rt: tokio::runtime::Handle,
    stats: Arc<ReadStats>,
}

impl TupleSource {
    async fn read(&self, i: usize) -> Result<Option<Vec<u8>>> {
        let start = Instant::now();
        let res = self.session.execute_unpaged(&self.q, (&self.file, i as i32)).await;
        self.stats.record(start, &res);
        Ok(res?.into_rows_result()?.maybe_first_row::<(Vec<u8>,)>()?.map(|(v,)| v))
    }
}

impl ChunkSource for TupleSource {
    fn fetch(&self, i: usize) -> Result<Option<Vec<u16>>> {
        let row = self.rt.block_on(self.read(i))?;
        Ok(row.map(|v| v.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect()))
    }

    fn entries(&self, idx: &[usize]) -> Vec<Option<u16>> {
        let rows = self.rt.block_on(join_all(idx.iter().map(|&i| self.read(i / TUPLE_CHUNK))));
        let out: Vec<Option<u16>> = idx
            .iter()
            .zip(rows)
            .map(|(&i, r)| {
                let v = r.ok().flatten()?;
                let k = 2 * (i % TUPLE_CHUNK);
                Some(u16::from_le_bytes([v[k], v[k + 1]])).filter(|&e| e >> 2 <= 16000)
            })
            .collect();
        self.stats.misses.fetch_add(out.iter().filter(|e| e.is_none()).count() as u64, Ordering::Relaxed);
        out
    }
}

/// One table as a worker sees it.
pub struct DbTable {
    pub layout: u64,
    /// Its key in ScyllaDB (see `table_key`), and for chain tables the target rank.
    pub key: u64,
    pub chain: Option<u8>,
    solver: Solver,
    base: u32,
    counts: Vec<usize>,
    packing: Packing,
    /// Per layer: first packed key of each partition.
    fences: Vec<Vec<u64>>,
}

impl DbTable {
    pub fn states(&self) -> usize {
        self.counts.iter().sum()
    }
}

/// Every complete table in ScyllaDB, plus lookup counters.
pub struct EndgameDb {
    session: Arc<Session>,
    q_block: PreparedStatement,
    pub tables: Vec<DbTable>,
    pub stats: ReadStats,
    pub tuple_stats: Arc<ReadStats>,
}

impl EndgameDb {
    pub async fn connect() -> Result<Self> {
        let session = crate::memory::connect_session().await?;
        let mut q_block = session
            .prepare(format!(
                "SELECT keys, vals FROM {KEYSPACE}.blocks WHERE layout = ? AND layer = ? AND part = ? \
                 AND first <= ? LIMIT 1"
            ))
            .await?;
        q_block.set_is_idempotent(true);
        let q_parts = session.prepare(format!("SELECT layer, part, first FROM {KEYSPACE}.parts WHERE layout = ?")).await?;
        let rows = session
            .query_unpaged(format!("SELECT layout, descr, base, counts, packing, complete FROM {KEYSPACE}.tables"), &[])
            .await?
            .into_rows_result()?;
        let mut tables = Vec::new();
        for row in rows.rows::<(i64, String, i32, Vec<i64>, i64, Option<bool>)>()? {
            let (layout, descr, base, counts, packing, complete) = row?;
            if complete != Some(true) {
                eprintln!("endgame table {:016x} in ScyllaDB is incomplete, skipped", layout as u64);
                continue;
            }
            let mut fences: Vec<Vec<u64>> = vec![Vec::new(); counts.len()];
            let mut parts = session.execute_iter(q_parts.clone(), (layout,)).await?.rows_stream::<(i32, i32, i64)>()?;
            while let Some((layer, part, first)) = parts.try_next().await? {
                let f = &mut fences[layer as usize];
                if f.len() <= part as usize {
                    f.resize(part as usize + 1, u64::MAX);
                }
                f[part as usize] = first as u64;
            }
            let (key, (table_layout, solver)) = (layout as u64, Table::describe(&descr));
            let chain = (key != table_layout).then_some((key >> 60) as u8);
            tables.push(DbTable {
                layout: table_layout,
                key,
                chain,
                solver,
                base: base as u32,
                counts: counts.iter().map(|&c| c as usize).collect(),
                packing: Packing::new(packing as u64),
                fences,
            });
        }
        Ok(EndgameDb { session: Arc::new(session), q_block, tables, stats: ReadStats::default(), tuple_stats: Default::default() })
    }

    pub fn session(&self) -> Arc<Session> {
        self.session.clone()
    }

    /// Macroxue table `file` (complete in ScyllaDB, else an error) as a chunk source for
    /// `xue::Tuple::remote`; its reads block on `rt`.
    pub async fn tuple_source(&self, file: &str, rt: tokio::runtime::Handle) -> Result<Arc<dyn ChunkSource>> {
        let row = self
            .session
            .query_unpaged(format!("SELECT complete FROM {KEYSPACE}.tuple_files WHERE file = ?"), (file,))
            .await?
            .into_rows_result()?
            .maybe_first_row::<(Option<bool>,)>()?;
        if row != Some((Some(true),)) {
            bail!("{file} is not loaded into ScyllaDB (endgame-load --tuples)");
        }
        let mut q = self
            .session
            .prepare(format!("SELECT vals FROM {KEYSPACE}.tuple_chunks WHERE file = ? AND chunk = ?"))
            .await?;
        q.set_is_idempotent(true);
        Ok(Arc::new(TupleSource { session: self.session.clone(), q, file: file.to_string(), rt, stats: self.tuple_stats.clone() }))
    }

    /// Success probability of afterstate `a` in table `t` (0 if it was never reachable).
    pub async fn value(&self, t: &DbTable, a: u64) -> Result<f32> {
        let s = tile_sum(a);
        if s < t.base || (s - t.base) as usize / 2 >= t.counts.len() {
            return Ok(0.0);
        }
        let k = (s - t.base) as usize / 2;
        if t.counts[k] == 0 || !t.packing.fixed_match(a) {
            return Ok(0.0);
        }
        let p = t.packing.pack(a);
        let part = t.fences[k].partition_point(|&f| f <= p);
        if part == 0 {
            return Ok(0.0);
        }
        let start = Instant::now();
        let res = self
            .session
            .execute_unpaged(&self.q_block, (t.key as i64, k as i32, part as i32 - 1, p as i64))
            .await;
        self.stats.record(start, &res);
        let row = res?;
        let Some((keys, vals)) = row.into_rows_result()?.maybe_first_row::<(Vec<u8>, Vec<u8>)>()? else {
            return Ok(0.0);
        };
        Ok(match t.packing.find(&keys, p) {
            Some(i) => u16::from_le_bytes([vals[2 * i], vals[2 * i + 1]]) as f32 / 65535.0,
            None => 0.0,
        })
    }

    /// Like `Table::suggest`, with the afterstates' values read from ScyllaDB concurrently.
    pub async fn suggest(&self, b: u64) -> Result<Option<(f32, usize)>> {
        for t in self.tables.iter().filter(|t| t.chain.is_none()) {
            let Some(pr) = probes(&t.solver, t.layout, b) else { continue };
            // Values of the afterstates to look up, in probe order (a winning move needs none).
            let vals = join_all(pr.iter().filter_map(|&(_, a)| a).map(|a| self.value(t, a)))
                .await
                .into_iter()
                .collect::<Result<Vec<f32>>>()?;
            let mut it = vals.into_iter();
            return Ok(best_probe(&pr, |_| it.next().unwrap()));
        }
        Ok(None)
    }

    /// Every legal move's P(making the target) from the chain table `b` fits, if any
    /// (moves in `b`'s orientation), read concurrently.
    pub async fn chain_values(&self, b: u64, min_rank: u8) -> Result<Option<Vec<(f32, usize)>>> {
        for t in &self.tables {
            let Some(target) = t.chain else { continue };
            let Some(masked) = chain_masked(b, min_rank, t.layout, target) else { continue };
            let Some(pr) = probes(&t.solver, t.layout, masked) else { continue };
            let vals = join_all(pr.iter().map(|&(_, a)| async move {
                match a {
                    Some(a) => self.value(t, a).await,
                    None => Ok(1.0),
                }
            }))
            .await
            .into_iter()
            .collect::<Result<Vec<f32>>>()?;
            return Ok(Some(pr.iter().zip(vals).map(|(&(m, _), v)| (v, m)).collect()));
        }
        Ok(None)
    }
}
