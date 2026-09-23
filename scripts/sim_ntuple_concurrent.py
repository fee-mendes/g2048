"""Does TD stay stable with many concurrent games and batched counter increments?

K games advance round-robin, one move each per round. Increments are buffered
and applied every `--flush` rounds, like the runner's FLUSH_MS batching, so
every game reads weights that are up to one flush stale.

    python -m scripts.sim_ntuple_concurrent --games-at-once 64 --combine sum
    python -m scripts.sim_ntuple_concurrent --games-at-once 64 --combine mean
"""
import argparse
import random
import time
from collections import Counter

from engine.game2048 import MOVES, Game, slide
from engine.ntuple import Features
from loop.policy import PolicyConfig, td_increments, value


def main(a):
    rng = random.Random(0)
    feats = Features("4x4")
    cfg = PolicyConfig(alpha=a.alpha)
    w, pend_sum, pend_n = {}, {}, Counter()
    games = [[Game(seed=rng.random()), None] for _ in range(a.games_at_once)]
    done, scores, tiles, t0, rnd = 0, [], Counter(), time.time(), 0

    def add(inc):
        for f, d in inc.items():
            pend_sum[f] = pend_sum.get(f, 0) + d
            pend_n[f] += 1

    while done < a.games:
        rnd += 1
        for slot in games:
            g, prev = slot
            best = None
            for m in MOVES:
                after, gain = slide(g.board, m)
                if after != g.board:
                    fs = feats(after)
                    v = value(fs, w, cfg.scale)
                    if best is None or gain + v > best[0]:
                        best = (gain + v, m, fs, v)
            if best is None:
                if prev:
                    add(td_increments(prev[0], prev[1], 0.0, feats.count, cfg))
                scores.append(g.score)
                tiles[g.max_tile()] += 1
                done += 1
                slot[0], slot[1] = Game(seed=rng.random()), None
                if done % a.every == 0:
                    n = sum(tiles.values())
                    r = scores[-a.every:]
                    dist = " ".join(f"{t}:{100 * c / n:.1f}%" for t, c in sorted(tiles.items()) if t >= 256)
                    big = max((abs(x) for x in w.values()), default=0) / cfg.scale
                    print(f"games={done:>6} avg={sum(r) / len(r):7.0f} max|w|={big:10.1f}  {dist}  "
                          f"({time.time() - t0:.0f}s)", flush=True)
                    tiles = Counter()
                continue
            total, m, fs, v = best
            if prev:
                add(td_increments(prev[0], prev[1], total, feats.count, cfg))
            g.play(m)
            slot[1] = (fs, v)
        if rnd % a.flush == 0:
            for f, d in pend_sum.items():
                step = d if a.combine == "sum" else round(d / pend_n[f])
                w[f] = w.get(f, 0) + step
            pend_sum.clear()
            pend_n.clear()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-at-once", type=int, default=64)
    ap.add_argument("--flush", type=int, default=1, help="apply increments every N rounds")
    ap.add_argument("--combine", default="mean", choices=["sum", "mean"])
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--games", type=int, default=6000)
    ap.add_argument("--every", type=int, default=1000)
    main(ap.parse_args())
