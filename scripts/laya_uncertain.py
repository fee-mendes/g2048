"""Does Laya help where memory is uncertain?

    python -m scripts.laya_uncertain train --games 1500 --out models/memory_1500.pkl
    python -m scripts.laya_uncertain eval --memory models/memory_1500.pkl --games 100

train: n-tuple TD (1-ply, fast) for N games, recording how many TD updates every
       pattern received (what an `updates` counter next to each weight would hold).
eval:  the same seeded games under the runner's 2-ply search over that frozen memory.
       A decision is *uncertain* when either
         thin:  >= --thin-share of the candidate boards' patterns have < --min-updates updates
         close: memory's best two moves are within --close (relative) of each other
       and variants differ only on uncertain decisions:
         memory       memory's best move (the runner today)
         laya         fine-tuned Laya's best legal move
         laya_top2    Laya picks between memory's top two moves
         random_top2  coin flip between memory's top two (control)
"""
import argparse
import pickle
import random
import statistics
import time
from collections import Counter
from multiprocessing import Pool

from engine.canonical import canonical, to_canonical, to_real, transform
from engine.game2048 import MOVES, Game, slide
from engine.ntuple import Features
from loop.decider import QUESTIONS, laya_state
from loop.policy import PolicyConfig, best_legal, td_increments, value

M = None  # per-process memory: {"w", "n", "scale", "features"}


def cmd_train(a):
    feats = Features(a.tuples)
    cfg = PolicyConfig(alpha=0.1, scale=1000)
    w, n = {}, Counter()
    rng = random.Random(a.seed)
    scores, t0 = [], time.time()
    for gi in range(1, a.games + 1):
        g = Game(seed=rng.random())
        prev = None
        while True:
            best = None
            for m in MOVES:
                after, gain = slide(g.board, m)
                if after != g.board:
                    fs = feats(after)
                    v = value(fs, w, cfg.scale)
                    if best is None or gain + v > best[0]:
                        best = (gain + v, m, fs, v)
            target = 0.0 if best is None else best[0]
            if prev is not None:
                for f, d in td_increments(prev[0], prev[1], target, feats.count, cfg).items():
                    w[f] = w.get(f, 0) + d
                for f in set(prev[0]):
                    n[f] += 1
            if best is None:
                break
            prev = (best[2], best[3])
            g.play(best[1])
        scores.append(g.score)
        if gi % 500 == 0:
            print(f"games={gi} avg(last 500)={statistics.mean(scores[-500:]):.0f} rows={len(w)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    with open(a.out, "wb") as fh:
        pickle.dump({"tuples": a.tuples, "scale": cfg.scale, "weights": w, "updates": dict(n)}, fh)
    print(f"saved {len(w)} weights to {a.out}")


def _init(path):
    global M
    with open(path, "rb") as fh:
        d = pickle.load(fh)
    M = {"w": d["weights"], "n": d["updates"], "scale": d["scale"], "features": Features(d["tuples"])}


def _v(board):
    return value(M["features"](board), M["w"], M["scale"])


def _chance(after):
    empty = [i for i, e in enumerate(after) if e == 0]
    if not empty:
        return 0.0
    b, total = list(after), 0.0
    for i in empty:
        for e, p in ((1, 0.9), (2, 0.1)):
            b[i] = e
            best = None
            for m in MOVES:
                nxt, g2 = slide(b, m)
                if nxt != b:
                    v = g2 + _v(nxt)
                    if best is None or v > best:
                        best = v
            total += p * (best or 0.0)
        b[i] = 0
    return total / len(empty)


def analyze(args):
    """(ranked [(move, 2-ply value)], share of thinly trained patterns on the candidate boards)."""
    board, min_updates = args
    ranked, thin, total = [], 0, 0
    for m in MOVES:
        after, gain = slide(board, m)
        if after == board:
            continue
        ranked.append((m, gain + _chance(after)))
        for f in M["features"](after):
            total += 1
            thin += M["n"].get(f, 0) < min_updates
    ranked.sort(key=lambda x: -x[1])
    return ranked, thin / max(total, 1)


def cmd_eval(a):
    import laya
    agent = laya.load(a.model) if any(v.startswith("laya") for v in a.variants.split(",")) else None
    seeds = [random.Random(5000 + i).random() for i in range(a.games)]
    print(f"memory {a.memory}; model {a.model}; uncertain = thin (>= {a.thin_share:.0%} of patterns "
          f"< {a.min_updates} updates) or close (top two within {a.close:.0%})", flush=True)
    print(f"{'variant':<12} {'avg':>7} {'median':>7} {'1024 / 2048 / 4096':>20} {'uncertain':>9} "
          f"{'thin':>6} {'close':>6} {'changed':>8} {'laya=mem':>8}", flush=True)
    with Pool(a.procs, initializer=_init, initargs=(a.memory,)) as pool:
        for variant in a.variants.split(","):
            rng = random.Random(0)
            games = [Game(seed=s) for s in seeds]
            dec = unc = n_thin = n_close = changed = agree = asked = 0
            while True:
                active = [g for g in games if not g.is_over()]
                if not active:
                    break
                res = pool.map(analyze, [(g.board, a.min_updates) for g in active], chunksize=4)
                picks, need = [], []
                for g, (ranked, thin_share) in zip(active, res):
                    dec += 1
                    best = ranked[0][0]
                    thin = thin_share >= a.thin_share
                    close = len(ranked) > 1 and ranked[0][1] - ranked[1][1] <= a.close * max(abs(ranked[0][1]), 1.0)
                    n_thin += thin
                    n_close += close
                    unc += thin or close
                    if not (thin or close) or variant == "memory" or len(ranked) == 1:
                        picks.append(best)
                        continue
                    top2 = [ranked[0][0], ranked[1][0]]
                    if variant == "random_top2":
                        picks.append(rng.choice(top2))
                    else:
                        picks.append(None)
                        need.append((len(picks) - 1, g, [m for m, _ in ranked], top2))
                if need:
                    states, syms = [], []
                    for _, g, _, _ in need:
                        _, sym = canonical(g.board)
                        states.append(laya_state(transform(g.board, sym)))
                        syms.append(sym)
                    out = agent.predict_batch(states, QUESTIONS)
                    for (i, g, legal, top2), sym, r in zip(need, syms, out):
                        probs = {to_real(m, sym): p for m, p in r["answers"]["move"]["probabilities"].items()}
                        choice = best_legal(probs, top2 if variant == "laya_top2" else legal)
                        asked += 1
                        agree += choice == legal[0]
                        picks[i] = choice
                for g, (ranked, _), m in zip(active, res, picks):
                    changed += m != ranked[0][0]
                    g.play(m)
            scores = [g.score for g in games]
            tiles = Counter(g.max_tile() for g in games)
            dist = " / ".join(f"{100 * sum(c for t, c in tiles.items() if t >= x) / len(games):3.0f}%"
                              for x in (1024, 2048, 4096))
            print(f"{variant:<12} {statistics.mean(scores):7.0f} {statistics.median(scores):7.0f} {dist:>20} "
                  f"{100 * unc / dec:8.1f}% "
                  f"{100 * n_thin / dec:5.1f}% {100 * n_close / dec:5.1f}% {100 * changed / dec:7.1f}% "
                  f"{(100 * agree / asked if asked else 0):7.0f}%", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--games", type=int, default=1500)
    t.add_argument("--tuples", default="4x4")
    t.add_argument("--out", default="models/memory_1500.pkl")
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--memory", default="models/memory_1500.pkl")
    e.add_argument("--model", default="models/laya-2048")
    e.add_argument("--games", type=int, default=100)
    e.add_argument("--variants", default="memory,random_top2,laya_top2,laya")
    e.add_argument("--min-updates", type=int, default=50)
    e.add_argument("--thin-share", type=float, default=0.25)
    e.add_argument("--close", type=float, default=0.02)
    e.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval}[a.cmd](a)
