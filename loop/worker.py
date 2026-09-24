"""Game worker process: plays games, talks to ScyllaDB, asks the main process
for Laya decisions. Started by loop/runner.py (one per RUNNER_PROCS).

IPC with the main process is JSON lines over a local TCP socket:
  worker -> main  {"op": "hello", "wid"} | {"op": "laya", "id", "cells", "legal", "turn"}
                  {"op": "stats", ...} (reply to flush) | {"op": "spot", ...}
  main -> worker  {"op": "laya_res", "id", "move", "conf", "probs"} | {"op": "flush"}
                  {"op": "games", "n"} | {"op": "pause"} | {"op": "resume"} | {"op": "reset"}
                  {"op": "spot_delay", "ms"}
"""
import asyncio
import itertools
import json
import logging
import os
import random
import signal
import sys
import time

from engine.canonical import canonical, to_canonical, to_real, transform
from engine.game2048 import MOVES, Game, slide
from engine.ntuple import Features
from loop.memory import Memory
from loop.metrics import WorkerStats
from loop.policy import Option, PolicyConfig, choose, coverage, td_increments, value

log = logging.getLogger("worker")


def env(name, default, cast=str):
    return cast(os.environ.get(name, default))


class Worker:
    def __init__(self, wid, port):
        self.wid, self.port = wid, port
        self.features = Features(env("TUPLES", "4x4"))
        self.policy = PolicyConfig(epsilon=env("EPSILON", 0.0, float),
                                   min_coverage=env("MIN_COVERAGE", 0.5, float),
                                   alpha=env("ALPHA", 0.1, float),
                                   scale=env("WEIGHT_SCALE", 1000, int))
        self.n_spotlight = env("SPOTLIGHT_GAMES", 6, int) if wid == 0 else 0
        self.spot_delay = env("SPOTLIGHT_DELAY_MS", 25, float) / 1000   # 0: full speed, ~10 frames/s
        self.stats = WorkerStats()
        self.memory = Memory(on_read=self.stats.read, on_write=self.stats.write,
                             writers=env("TOTAL_WRITERS", env("RUNNER_PROCS", 1, int), int))
        self.rng = random.Random()
        self.games = {}                 # slot -> task
        self.running = asyncio.Event()
        self.running.set()
        self.generation = 0
        self.pending = {}               # laya request id -> future
        self.ids = itertools.count()

    # --- IPC ------------------------------------------------------------------
    def send(self, msg):
        self.writer.write((json.dumps(msg, separators=(",", ":")) + "\n").encode())

    async def decide(self, cells, legal, turn):
        rid = next(self.ids)
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        self.send({"op": "laya", "id": rid, "cells": cells, "legal": legal, "turn": turn})
        return await fut

    async def serve(self):
        reader, self.writer = await asyncio.open_connection("127.0.0.1", self.port, limit=1 << 22)
        self.send({"op": "hello", "wid": self.wid})
        while True:
            line = await reader.readline()
            if not line:  # main process went away
                os._exit(0)
            msg = json.loads(line)
            op = msg["op"]
            if op == "laya_res":
                fut = self.pending.pop(msg["id"], None)
                if fut and not fut.done():
                    if "error" in msg:
                        fut.set_exception(RuntimeError(msg["error"]))
                    else:
                        fut.set_result((msg["move"], msg["conf"], msg["probs"]))
            elif op == "flush":
                self.send({"op": "stats", "wid": self.wid, "active": self.active(),
                           "laya_pending": len(self.pending),
                           "lost_callbacks": Memory.lost_callbacks, **self.stats.flush()})
            elif op == "games":
                self.set_games(msg["n"])
            elif op == "spot_delay":
                self.spot_delay = msg["ms"] / 1000
            elif op == "pause":
                self.running.clear()
            elif op == "resume":
                self.running.set()
            elif op == "reset":
                self.generation += 1
                self.memory.drop_pending()

    # --- games ------------------------------------------------------------------
    def active(self):
        return sum(1 for t in self.games.values() if not t.done())

    def set_games(self, n):
        for slot in list(self.games):
            if slot >= n:
                self.games.pop(slot).cancel()
        for slot in range(n):
            if slot not in self.games or self.games[slot].done():
                self.games[slot] = asyncio.create_task(self.game_loop(slot))

    async def game_loop(self, slot):
        while True:
            try:
                await self.play_game(slot)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("game failed")
                await asyncio.sleep(1)

    async def play_game(self, slot):
        g = Game(seed=self.rng.random())
        spot = slot < self.n_spotlight
        gen = self.generation
        cfg, n_feat = self.policy, self.features.count
        prev = None                    # (patterns, value) of the previous afterstate, for TD
        last_frame = 0.0
        while True:
            if not self.running.is_set():
                await self.running.wait()
            # One option per legal move: its afterstate (deterministic, before the
            # random tile), the points it scores now, and the afterstate's patterns.
            opts = []
            for m in MOVES:
                after, gain = slide(g.board, m)
                if after != g.board:
                    opts.append((m, gain, self.features(after)))
            if not opts:
                break
            try:
                weights = await self.memory.read_weights({f for _, _, fs in opts for f in fs})
            except Exception:
                weights = {}
            options = [Option(m, gain, value(fs, weights, cfg.scale), coverage(fs, weights))
                       for m, gain, fs in opts]
            move, path = choose(options, self.rng, cfg)
            conf = probs = None
            if move is None:
                # Memory barely knows these boards: Laya picks, seeing the board in
                # canonical orientation (so symmetric boards share one cached answer).
                _, sym = canonical(g.board)
                legal = [to_canonical(m, sym) for m, _, _ in opts]
                cm, conf, probs = await self.decide(transform(g.board, sym), legal, g.turns)
                move = to_real(cm, sym)
                probs = {to_real(m, sym): v for m, v in probs.items()}
            i = next(i for i, o in enumerate(options) if o.move == move)
            chosen, feats = options[i], opts[i][2]
            # TD(0): the previous afterstate led to (points now + value of this afterstate).
            if prev is not None and gen == self.generation:
                self.memory.add(td_increments(prev[0], prev[1], chosen.total, n_feat, cfg))
            prev = (feats, chosen.value)
            _, moved = g.play(move)
            if not moved:  # every path picks a legal move; this is only a safety net
                path = "fallback"
                g.play(opts[0][0])
                prev = (opts[0][2], options[0].value)
            self.stats.decision(path, g.turns)
            if spot:
                now = time.monotonic()
                if self.spot_delay or now - last_frame >= 0.1:
                    self.publish_spot(slot, g, path, move, options, probs, conf)
                    last_frame = now
                if self.spot_delay:
                    await asyncio.sleep(self.spot_delay)
        if gen == self.generation:  # a reset happened mid-game: don't write stale outcomes
            if prev is not None:     # game over: nothing more to score after the last afterstate
                self.memory.add(td_increments(prev[0], prev[1], 0.0, n_feat, cfg))
            self.stats.game_done(g.score, g.max_tile())
        if spot:
            self.publish_spot(slot, g, "over", None, [], None, None)
            await asyncio.sleep(2)

    def publish_spot(self, slot, g, path, move, options, probs, conf):
        mem = {o.move: {"value": round(o.total), "gain": o.gain, "coverage": round(o.coverage, 2)}
               for o in options}
        self.send({"op": "spot", "slot": slot, "board": g.tile_values(), "score": g.score,
                   "turn": g.turns, "path": path, "move": move, "mem": mem,
                   "probs": probs, "conf": conf})

    def dump(self):
        """SIGUSR1: log where this worker's tasks are waiting (kill -USR1 <pid>)."""
        sites = {}
        for t in asyncio.all_tasks():
            frames = t.get_stack()
            where = "%s:%d %s" % (frames[-1].f_code.co_filename.rsplit("/", 1)[-1], frames[-1].f_lineno,
                                  frames[-1].f_code.co_name) if frames else "?"
            sites[where] = sites.get(where, 0) + 1
        log.warning("worker %d: %d games, laya pending %d, write permits free %d, lost callbacks %d\n  %s",
                    self.wid, self.active(), len(self.pending), self.memory._write_sem._value,
                    Memory.lost_callbacks,
                    "\n  ".join("%5d  %s" % (n, w) for w, n in sorted(sites.items(), key=lambda x: -x[1])))

    async def main(self):
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGUSR1, self.dump)
        await loop.run_in_executor(None, self.memory.connect)
        asyncio.create_task(self.memory.flusher())
        await self.serve()


def main():
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s w%(process)d %(name)s %(message)s")
    wid, port = int(sys.argv[1]), int(sys.argv[2])
    try:
        import uvloop
        uvloop.install()
    except ImportError:
        pass
    asyncio.run(Worker(wid, port).main())


if __name__ == "__main__":
    main()
