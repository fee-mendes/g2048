"""Offline experiments: the runner's policy with a dict instead of ScyllaDB.

Answers "does the memory get reused, and does play improve?" in minutes, with
the max-tile distribution per window.

    python -m scripts.simulate                                  # afterstate policy (the runner's)
    python -m scripts.simulate --key rel2m --credit td
    python -m scripts.simulate --policy action --key rel1m      # original spec: (board, move) memory
    python -m scripts.simulate --policy goal                    # rank on P(reach target tile)

afterstate: memory[key(slide(board, move))] = mean points scored after reaching
            that afterstate; loop.policy.choose (UCB on gain + value).
            credit "mc" = final - score_after (what the runner writes) or "td"
            (next gain + next afterstate's current value).
action:     memory[(key(board), move)] = mean points after playing move from board;
            UCB over moves once the board has been seen (MIN_PLAYS=1).
goal/blend: afterstate memory plus "reached 256..4096" counters; rank on P(reach an
            adaptive target tile) first, or on mean score plus a P bonus. Both did
            worse than plain mean future score (30k games: 3.2k / 4.5k vs 4.9k avg).
"""
import argparse
import math
import random
import time
from collections import Counter, defaultdict

from engine.canonical import canonical, to_canonical
from engine.game2048 import MOVES, Game, slide
from loop.policy import Option, PolicyConfig, choose


def run_afterstate(args, rng):
    mem = {}  # key -> [n, sum]
    cfg = PolicyConfig(epsilon=args.epsilon, ucb_c=args.ucb_c)
    scores, tiles, hits, total = [], Counter(), 0, 0
    t0 = time.time()
    for gi in range(1, args.games + 1):
        g = Game(seed=rng.random())
        traj = []  # (after_key, score_after)
        prev = None  # for TD: previous afterstate key
        while True:
            opts, keys = [], {}
            for m in MOVES:
                after, gain = slide(g.board, m)
                if after != g.board:
                    k = canonical(after, args.key)[0]
                    n, s_ = mem.get(k, (0, 0))
                    opts.append(Option(m, gain, n, s_))
                    keys[m] = k
            if not opts:
                break
            total += 1
            m, path = choose(opts, rng, cfg)
            if m is None:
                m = rng.choice(opts).move                 # decider stub
            else:
                hits += 1
            o = next(x for x in opts if x.move == m)
            if args.credit == "td" and prev is not None:
                e = mem.setdefault(prev, [0, 0])
                e[0] += 1
                e[1] += o.value
            g.play(m)
            traj.append((keys[m], g.score))
            prev = keys[m]
        if args.credit == "td":
            mem.setdefault(prev, [0, 0])[0] += 1          # terminal: nothing more to score
        else:
            for k, after_score in traj:
                e = mem.setdefault(k, [0, 0])
                e[0] += 1
                e[1] += g.score - after_score
        scores.append(g.score)
        tiles[g.max_tile()] += 1
        if gi % args.every == 0:
            report(gi, hits, total, len(mem), scores[-args.every:], tiles, t0)
            hits = total = 0
            tiles = Counter()


TILES = (256, 512, 1024, 2048, 4096)


def run_goal(args, rng):
    """Afterstate memory plus outcome counters: reached[t] = games from here whose
    final max tile was >= TILES[t]. Moves are ranked on P(reach target tile)
    ("goal": probability first, mean score as tie-break) or on mean score plus a
    probability bonus ("blend"). Target = smallest tile fewer than half of recent
    games reach, and at least twice the board's current max tile. P is shrunk
    toward the recent global rate with a prior worth `--prior` games."""
    mem = {}  # key -> [n, sum, r256, r512, r1024, r2048, r4096]
    scores, tiles, hits, total = [], Counter(), 0, 0
    recent = []  # final max tiles of recent games
    t0 = time.time()
    for gi in range(1, args.games + 1):
        window = recent[-1000:]
        rates = [sum(1 for x in window if x >= t) / len(window) if window else 0.0 for t in TILES]
        g_target = next((i for i, r in enumerate(rates) if r < 0.5), len(TILES) - 1)
        g = Game(seed=rng.random())
        traj = []
        while True:
            opts = []
            for m in MOVES:
                after, gain = slide(g.board, m)
                if after != g.board:
                    k = canonical(after, args.key)[0]
                    opts.append((m, gain, k, mem.get(k)))
            if not opts:
                break
            total += 1
            board_max = 1 << max(g.board)
            ti = g_target
            while ti < len(TILES) - 1 and TILES[ti] < 2 * board_max:
                ti += 1
            p0 = rates[ti]
            known = [o for o in opts if o[3]]
            if not known:
                m = rng.choice(opts)[0]
            else:
                hits += 1
                if rng.random() < args.epsilon:
                    m = min(opts, key=lambda o: ((o[3] or [0])[0], rng.random()))[0]
                else:
                    top_mean = max((o[1] + o[3][1] / o[3][0]) for o in known) or 1.0
                    n_all = sum((o[3] or [0])[0] for o in opts)

                    def score(o):
                        n = o[3][0] if o[3] else 0
                        mean = (o[1] + (o[3][1] / n if n else 0)) / top_mean
                        p = ((o[3][2 + ti] if o[3] else 0) + args.prior * p0) / (n + args.prior)
                        v = p + 0.1 * mean if args.policy == "goal" else mean + args.bonus * p
                        return v + args.ucb_c * math.sqrt(math.log(n_all + 1) / (n + 1))
                    m = max(opts, key=score)[0]
            k = next(o[2] for o in opts if o[0] == m)
            g.play(m)
            traj.append((k, g.score))
        final_tile = g.max_tile()
        reached = [final_tile >= t for t in TILES]
        for k, after_score in traj:
            e = mem.setdefault(k, [0] * (2 + len(TILES)))
            e[0] += 1
            e[1] += g.score - after_score
            for i, r in enumerate(reached):
                e[2 + i] += r
        recent.append(final_tile)
        scores.append(g.score)
        tiles[final_tile] += 1
        if gi % args.every == 0:
            report(gi, hits, total, len(mem), scores[-args.every:], tiles, t0)
            print(f"          target now {TILES[g_target]}", flush=True)
            hits = total = 0
            tiles = Counter()


def _legacy_choose(stats, legal, rng, epsilon, c=0.3):
    """The original per-(board, move) policy, kept as a baseline."""
    n_total = sum(stats[m][0] for m in legal if m in stats)
    if n_total < 1:
        return None
    if rng.random() < epsilon:
        least = min(stats.get(m, (0, 0))[0] for m in legal)
        return rng.choice([m for m in legal if stats.get(m, (0, 0))[0] == least])
    means = {m: stats[m][1] / stats[m][0] for m in legal if stats.get(m, (0, 0))[0] > 0}
    untried = [m for m in legal if m not in means]
    if untried:
        return untried[0]
    top = max(means.values()) or 1.0
    return max(legal, key=lambda m: means[m] / top + c * math.sqrt(math.log(n_total) / stats[m][0]))


def run_action(args, rng):
    mem = defaultdict(dict)
    scores, tiles, hits, total = [], Counter(), 0, 0
    t0 = time.time()
    for gi in range(1, args.games + 1):
        g = Game(seed=rng.random())
        traj = []
        while True:
            legal_real = g.legal_moves()
            if not legal_real:
                break
            key, sym = canonical(g.board, args.key)
            stats = {m: tuple(v) for m, v in mem[key].items()} if key in mem else {}
            legal = [to_canonical(m, sym) for m in legal_real]
            cm = _legacy_choose(stats, legal, rng, args.epsilon)
            total += 1
            if cm is None:
                cm = rng.choice(legal)
            else:
                hits += 1
            real = legal_real[legal.index(cm)]
            before = g.score
            g.play(real)
            traj.append((key, cm, before))
        for key, cm, before in traj:
            e = mem[key].setdefault(cm, [0, 0])
            e[0] += 1
            e[1] += g.score - before
        scores.append(g.score)
        tiles[g.max_tile()] += 1
        if gi % args.every == 0:
            report(gi, hits, total, len(mem), scores[-args.every:], tiles, t0)
            hits = total = 0
            tiles = Counter()


def report(gi, hits, total, keys, recent, tiles, t0):
    n = sum(tiles.values())
    dist = " ".join(f"{t}:{100 * c / n:.1f}%" for t, c in sorted(tiles.items()) if t >= 128)
    print(f"games={gi:>7} hit={hits / max(total, 1):6.1%} keys={keys:>8} "
          f"avg={sum(recent) / len(recent):6.0f}  max tile {dist}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="afterstate", choices=["afterstate", "action", "goal", "blend"])
    ap.add_argument("--key", default="rel2m")
    ap.add_argument("--games", type=int, default=30000)
    ap.add_argument("--every", type=int, default=5000)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--ucb-c", type=float, default=0.1)
    ap.add_argument("--credit", default="mc", choices=["mc", "td"])
    ap.add_argument("--prior", type=float, default=5.0, help="goal/blend: shrinkage, in games")
    ap.add_argument("--bonus", type=float, default=0.5, help="blend: weight of P(target)")
    a = ap.parse_args()
    run = {"afterstate": run_afterstate, "action": run_action, "goal": run_goal, "blend": run_goal}
    run[a.policy](a, random.Random(0))
