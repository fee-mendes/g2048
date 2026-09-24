"""Does TD stay stable with many concurrent games and batched counter increments?

K games advance round-robin, one move each per round. Increments are buffered
and applied every `--flush` rounds, like the runner's FLUSH_MS batching, so
every game reads weights that are up to one flush stale.

    python -m scripts.sim_ntuple_concurrent --games-at-once 64 --combine sum
    python -m scripts.sim_ntuple_concurrent --games-at-once 64 --combine mean
    python -m scripts.sim_ntuple_concurrent --games-at-once 60 --writers 6 --divide procs

With --writers W, games are split into W groups (worker processes), each
averaging its own increments per pattern; --divide then scales each group's
step: "procs" = 1/W (the runner today), "touched" = 1/(groups that touched the
pattern this flush; needs global knowledge), "local" = 1/min(W, this group's
touches; computable by a worker alone), "none" = 1.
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
    w = {}
    W = a.writers
    pend = [({}, Counter()) for _ in range(W)]     # per writer: sum, count
    games = [[Game(seed=rng.random()), None, i % W] for i in range(a.games_at_once)]
    done, scores, tiles, t0, rnd = 0, [], Counter(), time.time(), 0

    def add(inc, grp):
        ps, pn = pend[grp]
        for f, d in inc.items():
            ps[f] = ps.get(f, 0) + d
            pn[f] += 1

    while done < a.games:
        rnd += 1
        for slot in games:
            g, prev, grp = slot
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
                    add(td_increments(prev[0], prev[1], 0.0, feats.count, cfg), grp)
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
                add(td_increments(prev[0], prev[1], total, feats.count, cfg), grp)
            g.play(m)
            slot[1] = (fs, v)
        if rnd % a.flush == 0:
            touched = Counter(f for _, pn in pend for f in pn)
            for ps, pn in pend:
                for f, d in ps.items():
                    if a.combine == "sum":
                        step = d
                    else:
                        div = {"procs": W, "none": 1, "touched": touched[f],
                               "local": min(W, pn[f])}[a.divide]
                        # --cap K: the averaged step counts min(n, K) times (1 = pure average)
                        step = round(d / (pn[f] * div) * min(pn[f], a.cap))
                    w[f] = w.get(f, 0) + step
                ps.clear()
                pn.clear()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-at-once", type=int, default=64)
    ap.add_argument("--flush", type=int, default=1, help="apply increments every N rounds")
    ap.add_argument("--combine", default="mean", choices=["sum", "mean"])
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--writers", type=int, default=1)
    ap.add_argument("--cap", type=int, default=1, help="averaged step x min(touches, cap)")
    ap.add_argument("--divide", default="procs", choices=["procs", "none", "touched", "local"])
    ap.add_argument("--games", type=int, default=6000)
    ap.add_argument("--every", type=int, default=1000)
    main(ap.parse_args())
