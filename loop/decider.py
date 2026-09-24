"""Deciders for boards the memory hasn't seen enough: Laya (default) or random.

Laya supports many states per call (`Agent.predict_batch`), so pending decisions
from all games are micro-batched: a batch is flushed when it reaches LAYA_BATCH
items or LAYA_FLUSH_MS after its first item. Inference runs on a dedicated
thread, so games on the memory path never wait for the model.

The queue is a priority queue: each request's priority is its arrival time
minus a head start of LAYA_TURN_BONUS_MS per turn played. With an empty memory
(Laya is the bottleneck) the most advanced games are served first, so games
finish and write outcomes within minutes instead of all crawling forward
together; the aging keeps early-game requests from starving.

Laya sees the board in canonical orientation and answers in canonical moves.
The state deliberately omits the running score: that makes the answer a pure
function of the board, so it can be cached and never recomputed.
"""
import asyncio
import os
import random
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from loop.policy import best_legal

QUESTIONS = {
    "move": {
        "type": "choice",
        "instructions": "Which move is best in 2048 to keep the board open and merge tiles?",
        "criteria": {
            "U": "slide tiles up", "D": "slide tiles down",
            "L": "slide tiles left", "R": "slide tiles right",
        },
    }
}


def laya_state(cells):
    """Exponent board -> the JSON state given to Laya."""
    rows = [[(1 << e) if e else 0 for e in cells[r * 4:r * 4 + 4]] for r in range(4)]
    return {
        "board": rows,
        "empty_cells": sum(1 for e in cells if e == 0),
        "max_tile": max(max(r) for r in rows),
    }


class _LRU(OrderedDict):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def get_(self, k):
        v = self.get(k)
        if v is not None:
            self.move_to_end(k)
        return v

    def put(self, k, v):
        self[k] = v
        if len(self) > self.size:
            self.popitem(last=False)


class LayaDecider:
    name = "laya"

    def __init__(self, on_batch=None):
        """on_batch(n_states, seconds) is called after every model call (for metrics)."""
        self.device = os.environ.get("LAYA_DEVICE") or None  # None: laya picks cuda/mps/cpu
        # Hub id or a local checkpoint folder, e.g. one written by scripts/distill.py.
        self.model_id = os.environ.get("LAYA_MODEL", "convaiinnovations/laya")
        self.batch = int(os.environ.get("LAYA_BATCH", "64"))
        self.flush = float(os.environ.get("LAYA_FLUSH_MS", "10")) / 1000
        self.cache = _LRU(int(os.environ.get("LAYA_CACHE", "200000")))
        self.turn_bonus = float(os.environ.get("LAYA_TURN_BONUS_MS", "100")) / 1000
        self.on_batch = on_batch or (lambda n, s: None)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="laya")
        self.agent = None
        self.status = "loading"
        self.cache_hits = 0
        self.live = None                 # LiveTrainer when Laya keeps learning (positions mode)
        self._seq = 0

    async def start(self):
        import laya
        loop = asyncio.get_running_loop()
        self.agent = await loop.run_in_executor(
            self.pool, lambda: laya.load(self.model_id, device=self.device))
        tuned = "" if self.model_id == "convaiinnovations/laya" else ", " + os.path.basename(self.model_id.rstrip("/"))
        self.status = "ready (%s%s)" % (self.agent.device, tuned)
        self.queue = asyncio.PriorityQueue()
        self._task = asyncio.create_task(self._batcher())

    async def decide(self, cells, legal, turn=0):
        """Return (cmove, confidence, probabilities) for a canonical-orientation board."""
        ck = bytes(cells) if max(cells) < 256 else tuple(cells)
        hit = self.cache.get_(ck)
        if hit is None:
            fut = asyncio.get_running_loop().create_future()
            await self._ready()
            self._seq += 1
            prio = time.monotonic() - turn * self.turn_bonus
            self.queue.put_nowait((prio, self._seq, (ck, laya_state(cells), fut)))
            hit = await fut
        else:
            self.cache_hits += 1
        probs, conf = hit
        return best_legal(probs, legal), conf, probs

    async def _ready(self):
        while self.agent is None:
            await asyncio.sleep(0.2)

    async def _batcher(self):
        loop = asyncio.get_running_loop()
        while True:
            items = [(await self.queue.get())[2]]
            deadline = loop.time() + self.flush
            while len(items) < self.batch:
                try:
                    items.append(self.queue.get_nowait()[2])
                except asyncio.QueueEmpty:
                    left = deadline - loop.time()
                    if left <= 0:
                        break
                    try:
                        items.append((await asyncio.wait_for(self.queue.get(), left))[2])
                    except asyncio.TimeoutError:
                        break
            t = time.perf_counter()
            try:
                out = await loop.run_in_executor(
                    self.pool, self.agent.predict_batch, [s for _, s, _ in items], QUESTIONS)
            except Exception as e:
                for _, _, f in items:
                    f.done() or f.set_exception(e)
                continue
            self.on_batch(len(items), time.perf_counter() - t)
            for (ck, _, f), res in zip(items, out):
                a = res["answers"]["move"]
                val = (a["probabilities"], a["confidence"])
                self.cache.put(ck, val)
                f.done() or f.set_result(val)

    def reset(self):
        self.cache.clear()

    def enable_training(self, session):
        """Keep Laya learning from g2048.positions, in-process (loop/laya_live.py)."""
        asyncio.get_running_loop().create_task(self._training(session))

    async def _training(self, session):
        from loop.laya_live import LiveTrainer
        await self._ready()
        loop = asyncio.get_running_loop()
        # Set up on the inference thread (it touches the model).
        self.live = await loop.run_in_executor(self.pool, lambda: LiveTrainer(self, session))
        refresh_every = float(os.environ.get("LAYA_TRAIN_REFRESH_S", "60"))
        next_refresh = 0.0
        while True:
            if loop.time() >= next_refresh:
                await loop.run_in_executor(None, self.live.refresh)  # ScyllaDB + tokenizing
                if self.live.items and "pos0" not in self.live.status:
                    await loop.run_in_executor(self.pool, lambda: self.live.evaluate(initial=True))
                next_refresh = loop.time() + (refresh_every if self.live.items else 15)
            if not self.live.items or not self.queue.empty():
                await asyncio.sleep(0.05)  # decisions first
                continue
            await loop.run_in_executor(self.pool, self.live.step)

    async def reload(self, path):
        """Hot-swap to another checkpoint (e.g. from scripts/distill.py). Loads on the inference
        thread, so in-flight batches finish on the old model first; cached answers are dropped."""
        import laya
        loop = asyncio.get_running_loop()
        agent = await loop.run_in_executor(self.pool, lambda: laya.load(path, device=self.device))
        self.agent, self.model_id = agent, path
        self.cache.clear()
        self.status = "ready (%s, %s)" % (agent.device, os.path.basename(path.rstrip("/")))


class RandomDecider:
    """No model: uniform over legal moves. For machines without Laya, and as a baseline."""
    name = "random"
    status = "ready (random)"
    cache_hits = 0

    def __init__(self, on_batch=None):
        self.rng = random.Random()

    async def start(self):
        pass

    async def decide(self, cells, legal, turn=0):
        m = self.rng.choice(legal)
        return m, 0.0, {x: 1 / len(legal) for x in legal}

    def reset(self):
        pass


def make_decider(on_batch=None):
    kind = os.environ.get("DECIDER", "laya")
    return {"laya": LayaDecider, "random": RandomDecider}[kind](on_batch=on_batch)
