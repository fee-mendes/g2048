"""Offline prototype: n-tuple pattern memory instead of one coarse board key.

An afterstate is scored as the sum of learned values of small cell patterns
(the classic 2048 n-tuple network: four 6-cell tuples x 8 symmetries = 32
lookups per board). Every pattern keeps the exact tile values of its cells, so
nothing is blurred, yet patterns repeat constantly across games.

    python -m scripts.sim_ntuple --learn td          # TD(0) on afterstates (standard)
    python -m scripts.sim_ntuple --learn mc          # per-pattern mean future points (counter-style)
    python -m scripts.sim_ntuple --learn td --int-scale 1000   # TD with integer counter deltas

td:  V(after) += alpha * (r' + V(after') - V(after)), spread over the 32 features.
     Each update is an addition, so it maps onto ScyllaDB counters: store
     round(weight * scale) and increment by round(alpha * delta * scale).
mc:  each feature keeps (plays, future_points); V = mean of the features' means,
     exactly the current schema, one row per pattern instead of per board.
"""
import argparse
import random
import time
from collections import Counter

from engine.canonical import PERMS
from engine.game2048 import MOVES, Game, slide

TUPLES = {
    # Szubert & Jaskowski (2014): two "lines + one" and two "2x3 rectangles".
    "4x6": [(0, 1, 2, 3, 4, 5), (4, 5, 6, 7, 8, 9), (0, 1, 2, 4, 5, 6), (4, 5, 6, 8, 9, 10)],
    # Cheaper: two straight 4-cell lines and two 2x2 squares.
    "4x4": [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 4, 5), (5, 6, 9, 10)],
}


def features_fn(tuples):
    """Return f(board) -> list of (tuple_id, pattern_int) for all tuples x 8 symmetries."""
    idx = []
    for t, cells in enumerate(tuples):
        seen = set()
        for p in PERMS:
            mapped = tuple(p[i] for i in cells)
            if mapped not in seen:  # a tuple can be symmetric to itself
                seen.add(mapped)
                idx.append((t, mapped))

    def f(board):
        out = []
        for t, cells in idx:
            v = 0
            for c in cells:
                v = (v << 4) | (board[c] if board[c] < 16 else 15)
            out.append((t, v))
        return out
    return f, len(idx)


def run(args):
    rng = random.Random(0)
    feats, n_feat = features_fn(TUPLES[args.tuples])
    w = {}                                # TD: feature -> weight ; MC: feature -> [n, sum]
    alpha = args.alpha / n_feat
    scale = args.int_scale
    global_mean = [0, 0]                  # MC fallback for unseen features

    def value(fs):
        if args.learn == "td":
            if scale:
                return sum(w.get(f, 0) for f in fs) / scale
            return sum(w.get(f, 0.0) for f in fs)
        gm = global_mean[1] / global_mean[0] if global_mean[0] else 0.0
        tot = 0.0
        for f in fs:
            e = w.get(f)
            tot += (e[1] / e[0]) if e else gm
        return tot / len(fs)

    scores, tiles, t0, reads = [], Counter(), time.time(), []
    for gi in range(1, args.games + 1):
        g = Game(seed=rng.random())
        prev_fs = None
        traj = []
        while True:
            best = None
            turn_feats = set()
            for m in MOVES:
                after, gain = slide(g.board, m)
                if after == g.board:
                    continue
                fs = feats(after)
                turn_feats.update(fs)
                v = gain + value(fs)
                if best is None or v > best[0]:
                    best = (v, m, gain, fs)
            if best is None:
                break
            reads.append(len(turn_feats))
            if args.learn == "mc" and rng.random() < args.epsilon:
                legal = [m for m in MOVES if slide(g.board, m)[0] != g.board]
                m = rng.choice(legal)
                after, gain = slide(g.board, m)
                best = (None, m, gain, feats(after))
            v, m, gain, fs = best
            if args.learn == "td" and prev_fs is not None:
                target = gain + value(fs)
                delta = target - value(prev_fs)
                step = alpha * delta
                if scale:
                    step = round(step * scale)
                    if step:
                        for f in prev_fs:
                            w[f] = w.get(f, 0) + step
                else:
                    for f in prev_fs:
                        w[f] = w.get(f, 0.0) + step
            g.play(m)
            prev_fs = fs
            traj.append((fs, g.score))
        if args.learn == "td" and prev_fs is not None:  # terminal afterstate: target 0
            step = alpha * (0 - value(prev_fs))
            if scale:
                step = round(step * scale)
            for f in prev_fs:
                w[f] = w.get(f, 0) + step
        if args.learn == "mc":
            for fs, after_score in traj:
                fut = g.score - after_score
                global_mean[0] += 1
                global_mean[1] += fut
                for f in fs:
                    e = w.get(f)
                    if e is None:
                        w[f] = [1, fut]
                    else:
                        e[0] += 1
                        e[1] += fut
        scores.append(g.score)
        tiles[g.max_tile()] += 1
        if gi % args.every == 0:
            n = sum(tiles.values())
            recent = scores[-args.every:]
            dist = " ".join(f"{t}:{100 * c / n:.1f}%" for t, c in sorted(tiles.items()) if t >= 256)
            print(f"games={gi:>7} avg={sum(recent) / len(recent):7.0f} rows={len(w):>9} "
                  f"reads/turn={sum(reads) / len(reads):5.1f}  max tile {dist}  ({time.time() - t0:.0f}s)",
                  flush=True)
            tiles, reads = Counter(), []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--learn", default="td", choices=["td", "mc"])
    ap.add_argument("--tuples", default="4x6", choices=list(TUPLES))
    ap.add_argument("--games", type=int, default=30000)
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument("--alpha", type=float, default=0.1, help="TD step size before dividing by #features")
    ap.add_argument("--epsilon", type=float, default=0.05, help="mc only; TD is greedy")
    ap.add_argument("--int-scale", type=int, default=0, help="td: integer weights (counter-compatible)")
    run(ap.parse_args())
