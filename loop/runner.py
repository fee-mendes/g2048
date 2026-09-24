"""Main process: live web dashboard, /metrics, the shared Laya decider, and
RUNNER_PROCS game-worker processes (loop/worker.py).

    python -m loop.runner            # then open http://localhost:8048

Games are spread over several processes because a single Python process
saturates one core at a few thousand decisions per second, long before
ScyllaDB does. Laya lives here, once, so every worker's misses share one
micro-batching queue (and one model in GPU memory).
"""
import asyncio
import json
import logging
import os
import pathlib
import re
import signal
import subprocess
import sys
import time

import aiohttp
from aiohttp import WSMsgType, web
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest

from loop.decider import make_decider
from loop.memory import Memory
from loop.metrics import Aggregator, PromCollector

log = logging.getLogger("runner")
ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
RUST_WORKER = ROOT / "worker-rs" / "target" / "release" / "g2048-worker"


def env(name, default, cast=str):
    return cast(os.environ.get(name, default))


class Main:
    def __init__(self):
        # Game workers: the Rust worker (worker-rs/, one multi-threaded process) when it is
        # built, else Python worker processes (loop/worker.py). WORKER=rust|python forces one.
        kind = os.environ.get("WORKER", "auto")
        if kind == "auto":
            kind = "rust" if RUST_WORKER.exists() else "python"
        self.worker_kind = kind
        # MEMORY=positions (default): whole-board positions, Laya for unrecorded boards and kept
        # learning by loop/laya_trainer.py. MEMORY=ntuple: pattern weights (Rust or Python worker).
        self.memory_mode = os.environ.get("MEMORY", "positions")
        if self.memory_mode == "positions" and kind != "rust":
            raise SystemExit("MEMORY=positions needs the Rust worker: build it with "
                             "`cargo build --release --manifest-path worker-rs/Cargo.toml`")
        default_procs = 1 if kind == "rust" else max(1, min(8, (os.cpu_count() or 2) // 2))
        self.n_procs = env("RUNNER_PROCS", default_procs, int)
        # Rust: ~1.4k decisions/s saturates a laptop ScyllaDB node from ~16 games on; more
        # games only add queueing latency. Python workers need more games to keep busy.
        # positions: Laya decides most moves, so enough games to fill its batches (LAYA_BATCH=64).
        default_games = 64 if self.memory_mode == "positions" else 12 if self.worker_kind == "rust" else 60
        self.target_games = env("CONCURRENT_GAMES", default_games, int)
        self.laya_train = {}             # latest report from loop/laya_trainer.py
        self.n_spotlight = env("SPOTLIGHT_GAMES", 6, int)
        self.spot_delay_ms = env("SPOTLIGHT_DELAY_MS", 25, int)
        self.agg = Aggregator()
        self.decider = make_decider(on_batch=self.agg.laya_batch)
        self.memory = Memory()           # only for TRUNCATE on reset
        self.workers = {}                # wid -> StreamWriter
        self.flushes = {}                # wid -> latest stats reply
        self.active = {}                 # wid -> active games
        self.health = {}                 # wid -> last-second decisions, pending Laya, lost callbacks
        self.stalled_ticks = {}
        self.clients = set()
        self.spot = {}
        self.paused = False
        REGISTRY.register(PromCollector(self.agg, lambda: sum(self.active.values())))

    # --- workers ----------------------------------------------------------------
    def spawn_workers(self, port):
        env_ = {**os.environ, "RUNNER_PROCS": str(self.n_procs), "MEMORY": self.memory_mode}
        cmd = [str(RUST_WORKER)] if self.worker_kind == "rust" else [sys.executable, "-m", "loop.worker"]
        self.procs = [subprocess.Popen(cmd + [str(i), str(port)], cwd=ROOT, env=env_)
                      for i in range(self.n_procs)]

    def send(self, w, msg):
        w.write((json.dumps(msg, separators=(",", ":")) + "\n").encode())

    def distribute(self):
        """Split CONCURRENT_GAMES across workers; worker 0 also hosts the spotlight games."""
        n, k = self.target_games, self.n_procs
        for wid, w in self.workers.items():
            share = n // k + (1 if wid < n % k else 0)
            if wid == 0:
                share = max(share, min(self.n_spotlight, n))
            self.send(w, {"op": "spot_delay", "ms": self.spot_delay_ms})
            self.send(w, {"op": "games", "n": share})
            if self.paused:
                self.send(w, {"op": "pause"})

    async def on_worker(self, reader, writer):
        wid = None
        try:
            while line := await reader.readline():
                msg = json.loads(line)
                op = msg["op"]
                if op == "laya":
                    asyncio.create_task(self.laya(writer, msg))
                elif op == "stats":
                    self.active[msg["wid"]] = msg.pop("active")
                    self.health[msg["wid"]] = {"decisions": sum(msg["dec"].values()),
                                               "laya_pending": msg.pop("laya_pending"),
                                               "lost_callbacks": msg.pop("lost_callbacks")}
                    self.flushes[msg["wid"]] = msg
                elif op == "spot":
                    msg["type"] = "spot"
                    self.spot[msg["slot"]] = msg
                    await self.broadcast(msg)
                elif op == "hello":
                    wid = msg["wid"]
                    self.workers[wid] = writer
                    log.info("worker %d connected", wid)
                    if len(self.workers) == self.n_procs and self.decider.status.startswith("ready"):
                        self.distribute()
        finally:
            if wid is not None:
                self.workers.pop(wid, None)
                self.active.pop(wid, None)
                log.warning("worker %s disconnected", wid)

    async def laya(self, writer, msg):
        try:
            move, conf, probs = await self.decider.decide(msg["cells"], msg["legal"],
                                                            msg.get("turn", 0))
            self.send(writer, {"op": "laya_res", "id": msg["id"], "move": move, "conf": conf,
                               "probs": probs})
        except Exception as e:
            self.send(writer, {"op": "laya_res", "id": msg["id"], "error": str(e)})

    # --- control -----------------------------------------------------------------
    async def command(self, cmd):
        op = cmd.get("op")
        if op == "concurrency":
            self.target_games = max(0, min(int(cmd["value"]), 50000))
            self.distribute()
        elif op == "spot_delay":
            self.spot_delay_ms = max(0, min(int(cmd["ms"]), 2000))
            for w in self.workers.values():
                self.send(w, {"op": "spot_delay", "ms": self.spot_delay_ms})
        elif op in ("pause", "resume"):
            self.paused = op == "pause"
            for w in self.workers.values():
                self.send(w, {"op": op})
        elif op == "reset":
            for w in self.workers.values():
                self.send(w, {"op": "pause"})
                self.send(w, {"op": "reset"})
            await asyncio.get_running_loop().run_in_executor(None, self.memory.reset)
            self.decider.reset()
            self.agg.reset()
            self.spot.clear()
            if not self.paused:
                for w in self.workers.values():
                    self.send(w, {"op": "resume"})
            log.info("memory reset")
        await self.broadcast({"type": "status", "status": self.status()})

    def status(self):
        return {"decider": self.decider.name, "decider_status": self.decider.status,
                "tuples": env("TUPLES", "4x4"), "alpha": env("ALPHA", 0.1, float),
                "epsilon": env("EPSILON", 0.0, float), "concurrency": self.target_games,
                "procs": self.n_procs, "workers": len(self.workers), "paused": self.paused,
                "worker_kind": self.worker_kind, "spot_delay_ms": self.spot_delay_ms,
                "memory_mode": self.memory_mode, "laya_train": self.laya_train,
                # The Rust worker defaults to 2-ply search with a 1 s weight cache; Python is 1-ply.
                "search_depth": env("SEARCH_DEPTH", 2, int) if self.worker_kind == "rust" else 1,
                "weight_ttl_ms": env("WEIGHT_TTL_MS", 1000, int) if self.worker_kind == "rust" else 0,
                "workers_busy": sum(1 for h in self.health.values() if h["decisions"] > 0),
                "health": self.health,
                "laya_cache_hits": self.decider.cache_hits,
                "scylla": os.environ.get("SCYLLA_HOSTS", "127.0.0.1")}

    # --- once per second -------------------------------------------------------------
    async def ticker(self):
        n = 0
        while True:
            await asyncio.sleep(1)
            self.flushes = {}
            for w in self.workers.values():
                self.send(w, {"op": "flush"})
            for _ in range(40):  # wait up to 400 ms for every worker to answer
                if len(self.flushes) >= len(self.workers):
                    break
                await asyncio.sleep(0.01)
            point = self.agg.tick(list(self.flushes.values()),
                                  {"active": sum(self.active.values())})
            await self.broadcast({"type": "tick", "point": point, "summary": self.agg.summary(),
                                  "status": self.status()})
            self.check_stalls()
            n += 1
            if n % 30 == 0:  # hit-by-turn shows recent behaviour, not all-time
                self.agg.decay_turn_hits()

    def check_stalls(self):
        """Log a worker that has games but made no decision for 10 s (and ask it for a dump)."""
        if self.paused:
            return
        for wid, h in self.health.items():
            stalled = h["decisions"] == 0 and self.active.get(wid, 0) > 0
            self.stalled_ticks[wid] = self.stalled_ticks.get(wid, 0) + 1 if stalled else 0
            if self.stalled_ticks[wid] == 10:
                log.warning("worker %d stalled: %s", wid, h)
                self.procs[wid].send_signal(signal.SIGUSR1)

    async def scrape_server(self):
        """Server-side latency from ScyllaDB's own Prometheus endpoint (local runs).

        ScyllaDB Cloud has its own monitoring; set SCYLLA_METRICS_URL to use it here.
        """
        hosts = os.environ.get("SCYLLA_HOSTS", "127.0.0.1").split(",")
        default = f"http://{hosts[0]}:9180/metrics" if len(hosts) == 1 and not os.environ.get("SCYLLA_USER") else ""
        url = os.environ.get("SCYLLA_METRICS_URL", default)
        if not url:
            return
        pat = re.compile(r'^scylla_storage_proxy_coordinator_(read|write)_latency_bucket\{le="([^"]+)",'
                         r'scheduling_group_name="sl:default"\} (\S+)', re.M)
        prev = None
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as http:
            while True:
                try:
                    async with http.get(url) as r:
                        text = await r.text()
                    cur = {}
                    for kind, le, v in pat.findall(text):
                        cur.setdefault(kind, []).append((float(le), float(v)))
                    if prev:
                        out = {}
                        for kind in ("read", "write"):
                            a, b = prev.get(kind, []), cur.get(kind, [])
                            if len(a) == len(b) and b:
                                delta = [(le, vb - va) for (le, vb), (_, va) in zip(b, a)]
                                out[f"srv_{kind}_p50"] = _bucket_pct(delta, .5)
                                out[f"srv_{kind}_p99"] = _bucket_pct(delta, .99)
                        self.agg.server = out
                    prev = cur
                except Exception as e:
                    log.debug("server metrics scrape failed: %s", e)
                    self.agg.server = {}
                await asyncio.sleep(2)

    # --- http -------------------------------------------------------------------
    async def broadcast(self, msg):
        if not self.clients:
            return
        data = json.dumps(msg)
        for ws in list(self.clients):
            try:
                await ws.send_str(data)
            except Exception:
                self.clients.discard(ws)

    async def h_index(self, request):
        return web.FileResponse(WEB / "index.html")

    async def h_ws(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        await ws.send_str(json.dumps({"type": "hello", "history": list(self.agg.history),
                                      "status": self.status(), "spot": list(self.spot.values()),
                                      "n_spotlight": self.n_spotlight}))
        self.clients.add(ws)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    await self.command(json.loads(msg.data))
        finally:
            self.clients.discard(ws)
        return ws

    async def h_laya(self, request):
        """Progress from loop/laya_trainer.py; a checkpoint event hot-swaps the decider."""
        ev = await request.json()
        self.laya_train = {**self.laya_train, **ev, "at": time.time()}
        if ev.get("event") == "checkpoint" and hasattr(self.decider, "reload"):
            try:
                await self.decider.reload(ev["path"])
                log.info("Laya round %s loaded: held-out agreement %.1f%% -> %.1f%%",
                         ev.get("round"), 100 * ev.get("before", 0), 100 * ev.get("after", 0))
            except Exception as e:
                log.warning("could not load Laya checkpoint %s: %s", ev.get("path"), e)
        await self.broadcast({"type": "status", "status": self.status()})
        return web.json_response({"ok": True})

    def start_trainer(self):
        """LAYA_TRAIN=1 (default in positions mode with the Laya decider): keep Laya learning."""
        default = "1" if self.memory_mode == "positions" and self.decider.name == "laya" else "0"
        if os.environ.get("LAYA_TRAIN", default) != "1":
            return
        self.procs.append(subprocess.Popen([sys.executable, "-m", "loop.laya_trainer"], cwd=ROOT,
                                           env=dict(os.environ)))
        self.laya_train = {"event": "starting"}

    async def h_metrics(self, request):
        return web.Response(body=generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    async def main(self):
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.memory.connect)  # also creates the schema
        ipc = await asyncio.start_server(self.on_worker, "127.0.0.1", 0, limit=1 << 22)
        self.spawn_workers(ipc.sockets[0].getsockname()[1])
        app = web.Application()
        app.router.add_get("/", self.h_index)
        app.router.add_get("/ws", self.h_ws)
        app.router.add_get("/metrics", self.h_metrics)
        app.router.add_post("/api/laya", self.h_laya)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        port = env("PORT", 8048, int)
        await web.TCPSite(runner, "0.0.0.0", port).start()
        log.info("dashboard on http://localhost:%d  (Prometheus metrics on /metrics)", port)
        asyncio.create_task(self.ticker())
        asyncio.create_task(self.scrape_server())
        await self.decider.start()
        log.info("decider %s; %s memory; %d %s worker process(es), %d games", self.decider.status,
                 self.memory_mode, self.n_procs, self.worker_kind, self.target_games)
        self.distribute()
        self.start_trainer()
        await asyncio.Event().wait()

    def shutdown(self):
        for p in getattr(self, "procs", []):
            p.terminate()


def _bucket_pct(buckets, q):
    """Quantile from cumulative (le_microseconds, count) buckets, in ms."""
    total = buckets[-1][1] if buckets else 0
    if total <= 0:
        return None
    for le, c in buckets:
        if c >= q * total:
            return round(le / 1000, 3)
    return round(buckets[-1][0] / 1000, 3)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("cassandra").setLevel(logging.WARNING)
    m = Main()
    try:
        asyncio.run(m.main())
    except KeyboardInterrupt:
        pass
    finally:
        m.shutdown()


if __name__ == "__main__":
    main()
