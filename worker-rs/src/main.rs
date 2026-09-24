//! Started by the Python runner (loop/runner.py) as: g2048-worker <worker id> <ipc port>

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        anyhow::bail!("usage: g2048-worker <worker id> <ipc port>");
    }
    let (wid, port) = (args[1].parse()?, args[2].parse()?);
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(g2048_worker::worker::run(wid, port))
}
