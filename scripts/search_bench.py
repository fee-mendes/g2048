"""How much does looking ahead help? Same n-tuple weights, 1-ply vs 2-ply expectimax.

    python -m scripts.search_bench --teacher models/teacher_4x4.pkl --games 40 --depth 1,2

1-ply (the runner): argmax over moves of gain + V(afterstate).
2-ply expectimax:   argmax over moves of gain + E_spawn[ max over replies of gain' + V(afterstate') ],
                    the expectation over every empty cell x {2: 0.9, 4: 0.1}; a spawn with no
                    legal reply counts as 0 (game over).

Also reports distinct (tuple, pattern) lookups per decision, i.e. what one
decision would read from ScyllaDB without a cache.
"""
import argparse
import statistics
import time
from collections import Counter
from multiprocessing import Pool

import pickle

from engine.game2048 import MOVES, Game, slide
from engine.ntuple import Features


class Teacher:
    """n-tuple weights pickled by `python -m scripts.sim_ntuple --save`."""

    def __init__(self, path):
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        self.w, self.scale = d["weights"], d["scale"]
        self.features = Features(d["tuples"])

T = None


def _init(path):
    global T
    T = Teacher(path)


def value(board, seen):
    fs = T.features(board)
    seen.update(fs)
    return sum(T.w.get(f, 0) for f in fs) / T.scale


def chance(after, depth, seen):
    """Expected value of an afterstate: V at the horizon, else the average over
    tile spawns of the best reply (0 if a spawn leaves no legal move)."""
    if depth == 0:
        return value(after, seen)
    empty = [i for i, e in enumerate(after) if e == 0]
    board = list(after)
    total = 0.0
    for i in empty:
        for e, p in ((1, 0.9), (2, 0.1)):
            board[i] = e
            best = None
            for m in MOVES:
                nxt, gain = slide(board, m)
                if nxt != board:
                    v = gain + chance(nxt, depth - 1, seen)
                    if best is None or v > best:
                        best = v
            total += p * (best or 0.0)
        board[i] = 0
    return total / len(empty)


def choose(board, depth, seen):
    """depth = how many of our own moves to look at (1 = the runner's greedy)."""
    best, best_m = None, None
    for m in MOVES:
        after, gain = slide(board, m)
        if after == board:
            continue
        v = gain + chance(after, depth - 1, seen)
        if best is None or v > best:
            best, best_m = v, m
    return best_m


def play(job):
    seed, depth = job
    g = Game(seed=seed)
    lookups, moves, t0 = 0, 0, time.perf_counter()
    while True:
        seen = set()
        m = choose(g.board, depth, seen)
        if m is None:
            break
        lookups += len(seen)
        moves += 1
        g.play(m)
    return g.score, g.max_tile(), moves, lookups, time.perf_counter() - t0


def main(a):
    import random
    seeds = [random.Random(1000 + i).random() for i in range(a.games)]
    print(f"{'search':<8} {'avg':>7} {'median':>7} {'1024 / 2048 / 4096 / 8192':>28} {'moves':>6} "
          f"{'lookups/decision':>17} {'ms/decision':>12}", flush=True)
    with Pool(a.procs, initializer=_init, initargs=(a.teacher,)) as pool:
        for d in [int(x) for x in a.depth.split(",")]:
            res = pool.map(play, [(s, d) for s in seeds])
            scores = [r[0] for r in res]
            tiles = Counter(r[1] for r in res)
            dist = " / ".join(f"{100 * sum(c for t, c in tiles.items() if t >= x) / len(res):3.0f}%"
                              for x in (1024, 2048, 4096, 8192))
            moves = sum(r[2] for r in res)
            print(f"{d}-ply    {statistics.mean(scores):7.0f} {statistics.median(scores):7.0f} {dist:>28} "
                  f"{moves / len(res):6.0f} {sum(r[3] for r in res) / moves:17.0f} "
                  f"{1000 * sum(r[4] for r in res) / moves:12.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="models/teacher_4x4.pkl")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--depth", default="1,2")
    ap.add_argument("--procs", type=int, default=10)
    main(ap.parse_args())
