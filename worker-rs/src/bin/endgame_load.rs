//! Load a solved compact endgame table directory into ScyllaDB (see src/endgame_db.rs).
//! Connection settings come from the environment, as for the worker (SCYLLA_HOSTS, ...).
//!
//!   endgame-load /home/ubuntu/tables/l11semi [--from-layer K] [--concurrency N]
//!   endgame-load /home/ubuntu/tables/l11semi --verify 100000   # compare samples, no load
//!   endgame-load --tuples /mnt/nvme/runs/base/tuple_moves.11b     # a macroxue table file
//!   endgame-load --ntuple early /home/ubuntu/tables/ntuple/w6.bin  # an n-tuple network
//!   endgame-load --ntuple-check early 8   # play 8 games from ScyllaDB (seeds as `train eval`)

use g2048_worker::endgame_db;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut dir, mut from_layer, mut concurrency, mut verify) = (None, 0usize, 256usize, 0usize);
    let mut tuples = false;
    let mut ntuple: Option<String> = None;
    let mut ntuple_check: Option<(String, u64)> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--from-layer" => {
                i += 1;
                from_layer = args[i].parse()?;
            }
            "--concurrency" => {
                i += 1;
                concurrency = args[i].parse()?;
            }
            "--tuples" => tuples = true,
            "--ntuple-check" => {
                ntuple_check = Some((args[i + 1].clone(), args[i + 2].parse()?));
                i += 2;
                dir = Some(String::new());
            }
            "--ntuple" => {
                i += 1;
                ntuple = Some(args[i].clone());
            }
            "--verify" => {
                i += 1;
                verify = args[i].parse()?;
            }
            d => dir = Some(d.to_string()),
        }
        i += 1;
    }
    let dir = dir.expect("usage: endgame-load DIR [--from-layer K] [--concurrency N]");
    if verify > 0 {
        let db = endgame_db::EndgameDb::connect().await?;
        let bad = endgame_db::verify(&db, std::path::Path::new(&dir), verify).await?;
        eprintln!("{verify} samples: {bad} mismatches");
        std::process::exit((bad > 0) as i32);
    }
    let session = g2048_worker::memory::connect_session().await?;
    if let Some((name, games)) = ntuple_check {
        return check_ntuple(session, &name, games).await;
    }
    let t0 = std::time::Instant::now();
    if let Some(name) = ntuple {
        return g2048_worker::ntuple_db::load(&session, &dir, &name, concurrency).await;
    }
    if tuples {
        return endgame_db::load_tuples(&session, std::path::Path::new(&dir), concurrency).await;
    }
    endgame_db::load(&session, std::path::Path::new(&dir), from_layer, concurrency).await?;
    eprintln!("loaded {dir} in {:.0}s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// Play `games` games with the network read from ScyllaDB, seeds 1_000_000.. like
/// `train eval`, all at once; prints the same summary line plus the read load.
async fn check_ntuple(session: scylla::client::session::Session, name: &str, games: u64) -> anyhow::Result<()> {
    use g2048_worker::game::Game;
    use std::sync::atomic::Ordering;
    let db = std::sync::Arc::new(g2048_worker::ntuple_db::NtupleDb::connect(std::sync::Arc::new(session), name).await?);
    let t0 = std::time::Instant::now();
    let results = futures::future::join_all((0..games).map(|gi| {
        let db = db.clone();
        tokio::spawn(async move {
            let mut g = Game::new(1_000_000 + gi);
            let mut n = 0u64;
            while let Some((m, _)) = db.best_move(&g.board).await.unwrap() {
                g.play(m);
                n += 1;
            }
            (g.score, g.max_tile(), n)
        })
    }))
    .await;
    let secs = t0.elapsed().as_secs_f64();
    let mut r: Vec<(u64, u64, u64)> = results.into_iter().map(|x| x.unwrap()).collect();
    let moves: u64 = r.iter().map(|x| x.2).sum();
    r.sort();
    let n = r.len() as f64;
    let reach = |t: u64| 100.0 * r.iter().filter(|x| x.1 >= t).count() as f64 / n;
    println!(
        "scylla depth 2 games={} avg={:.0} median={} 8192={:.1}% 16384={:.1}% 32768={:.1}%",
        r.len(),
        r.iter().map(|x| x.0).sum::<u64>() as f64 / n,
        r[r.len() / 2].0,
        reach(8192),
        reach(16384),
        reach(32768)
    );
    let reads = db.stats.reads.load(Ordering::Relaxed);
    let reqs = db.requests.load(Ordering::Relaxed);
    println!("{reqs} requests, {:.1} per move", reqs as f64 / moves as f64);
    println!(
        "{moves} moves in {secs:.0}s ({:.0} moves/s); {reads} reads, {:.0} per move, {:.0} reads/s; {}",
        moves as f64 / secs,
        reads as f64 / moves as f64,
        reads as f64 / secs,
        db.stats.summary()
    );
    Ok(())
}
