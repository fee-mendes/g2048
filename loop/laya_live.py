"""Laya keeps learning from the positions table while it plays (MEMORY=positions).

In-process, on the decider's own model, one copy on the GPU: training steps run on
the same thread as inference and only when no decision is waiting, so the GPU is
used in turns and decisions always go first. Only the top encoder layers and the
decision head are trained (LAYA_TRAIN_LAYERS, default 4), which keeps the extra
GPU memory for gradients and optimizer state small.

Training data (refreshed every LAYA_TRAIN_REFRESH_S from ScyllaDB): every recorded
(board, move) row. Its average outcome (points scored after the move) is compared
with the average for boards at the same stage of the game (log2 of the tile sum):
above average -> positive example ("prefer this move here"), below -> negative
("avoid this move here"). So a move that turned out badly becomes a correction.
"""
import logging
import math
import os
import random
import time
from collections import defaultdict

from cassandra.query import SimpleStatement

from engine.positions import ENUM_TO_MOVE, decode
from loop.laya_train import LayaTrainer

log = logging.getLogger("laya-live")


def env(name, default, cast=str):
    return cast(os.environ.get(name, default))


def stage(cells):
    """Stage of the game: log2 of the sum of the tiles on the board."""
    return int(math.log2(max(2, sum(1 << e for e in cells if e))))


def build_examples(rows):
    """rows: (board bigint, move enum, plays, summed score) -> (cells, move, sign) examples."""
    decoded = [(decode(b), m, p, s) for b, m, p, s in rows if p]
    tot, cnt = defaultdict(float), defaultdict(int)
    for cells, _, p, s in decoded:
        st = stage(cells)
        tot[st] += s
        cnt[st] += p
    out = []
    for cells, m, p, s in decoded:
        st = stage(cells)
        out.append((cells, ENUM_TO_MOVE[m], 1 if s / p >= tot[st] / cnt[st] else -1))
    return out


class LiveTrainer:
    def __init__(self, decider, session):
        self.decider = decider
        self.session = session
        self.trainer = LayaTrainer(agent=decider.agent, lr=env("LAYA_TRAIN_LR", 2e-5, float),
                                   batch=env("LAYA_TRAIN_BATCH", 32, int),
                                   top_layers=env("LAYA_TRAIN_LAYERS", 4, int))
        self.rows_per_refresh = env("LAYA_TRAIN_ROWS", 100000, int)
        self.min_examples = env("LAYA_TRAIN_MIN", 1000, int)
        self.eval_every = env("LAYA_TRAIN_EVAL_EVERY", 200, int)
        self.items, self.held = [], []
        self.losses = []
        self.status = {"event": "waiting", "examples": 0, "need": self.min_examples, "steps": 0}

    def refresh(self):
        """Sample rows from a random token onward (wrapping), rebuild the example set.
        Runs on a regular thread: ScyllaDB reads + tokenization, no GPU."""
        start = random.randint(-(1 << 63), (1 << 63) - 1)
        rows = []
        for where in ("token(board) >= %s", "token(board) < %s"):
            stmt = SimpleStatement(f"SELECT board, move, plays, score FROM g2048.positions WHERE {where}",
                                   fetch_size=5000)
            for r in self.session.execute(stmt, (start,)):
                rows.append((r.board, r.move, r.plays or 0, r.score or 0))
                if len(rows) >= self.rows_per_refresh:
                    break
            if len(rows) >= self.rows_per_refresh:
                break
        examples = build_examples(rows)
        if len(examples) < self.min_examples:
            self.status.update(event="waiting", examples=len(examples), need=self.min_examples)
            return
        random.shuffle(examples)
        n_held = min(1000, len(examples) // 10)
        held, items = self.trainer.encode(examples[:n_held]), self.trainer.encode(examples[n_held:])
        self.items, self.held = items, held
        self.status.update(examples=len(items), positives=sum(1 for e in examples if e[2] > 0),
                           refreshed=time.time())
        log.info("Laya training data: %d examples (%d positive) from %d rows", len(items),
                 self.status["positives"], len(rows))

    def evaluate(self, initial=False):
        """Held-out rates (GPU; called on the inference thread)."""
        pos, neg = self.trainer.rates(self.held)
        self.status.update(pos=pos, neg=neg)
        if initial:
            self.status.update(pos0=pos, neg0=neg)

    def step(self):
        """One training step (GPU; called on the inference thread when no decision is waiting)."""
        if not self.items:
            return
        self.losses.append(self.trainer.step(self.items))
        steps = self.trainer.steps_done
        self.status.update(event="training", steps=steps)
        if steps % self.eval_every == 0:
            self.evaluate()
            self.status["loss"] = sum(self.losses) / len(self.losses)
            self.losses = []
            self.decider.cache.clear()  # answers from the old weights are stale
            log.info("Laya step %d: loss %.3f, picks good moves %.1f%% (was %.1f%%), avoids bad ones "
                     "%.1f%% (was %.1f%%)", steps, self.status["loss"], 100 * (self.status["pos"] or 0),
                     100 * (self.status.get("pos0") or 0), 100 * (self.status["neg"] or 0),
                     100 * (self.status.get("neg0") or 0))
