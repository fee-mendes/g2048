"""Golden test vectors from the Python implementation, for the Rust worker's tests
(worker-rs/tests/parity.rs). Regenerate after changing engine/ or loop/policy.py:

    python -m scripts.gen_rust_vectors > worker-rs/tests/vectors.json
"""
import json
import random

from engine.canonical import INV_MOVE_MAP, MOVE_MAP, PERMS, canonical, transform
from engine.game2048 import MOVES, Game, slide
from engine.ntuple import Features
from engine.positions import position_key
from loop.memory import flush_steps
from loop.metrics import lat_index
from loop.policy import PolicyConfig, td_increments

rng = random.Random(7)
boards = []
for _ in range(300):
    g = Game(seed=rng.random())
    for _ in range(rng.randrange(0, 400)):
        lm = g.legal_moves()
        if not lm:
            break
        g.play(rng.choice(lm))
    boards.append(list(g.board))
boards.append([15, 14, 13, 12] + [0] * 12)
boards.append([16, 17, 1, 1] + [0] * 12)  # exponents above 15 are capped in patterns

f44, f46 = Features("4x4"), Features("4x6")
out = {
    "perms": [list(p) for p in PERMS],
    "move_map": MOVE_MAP,
    "inv_move_map": INV_MOVE_MAP,
    "boards": [],
    "td": [],
    "flush": [],
    "lat": [],
}
for b in boards:
    key, sym = canonical(b)
    out["boards"].append({
        "board": b,
        "slides": {m: list(slide(b, m)) for m in MOVES},
        "f44": [list(f) for f in f44(b)],
        "f46": [list(f) for f in f46(b)],
        "canonical": [key, sym],
        "transform_sym": transform(b, sym),
        "position_key": position_key(b)[0],
    })
for _ in range(200):
    feats = [(rng.randrange(4), rng.randrange(1 << 16)) for _ in range(rng.randrange(1, 40))]
    feats += feats[:rng.randrange(0, 5)]
    cfg = PolicyConfig(alpha=rng.choice([0.1, 0.5, 1.0]), scale=rng.choice([1000, 100]))
    old, target = rng.uniform(-500, 5000), rng.uniform(-500, 5000)
    inc = td_increments(feats, old, target, 32, cfg)
    out["td"].append({"features": [list(f) for f in feats], "old": old, "target": target,
                      "alpha": cfg.alpha, "scale": cfg.scale,
                      "increments": [[t, p, d] for (t, p), d in sorted(inc.items())]})
for _ in range(200):
    batch = {(0, i): [rng.randrange(-100000, 100000), rng.randrange(1, 30)] for i in range(5)}
    w = rng.randrange(1, 9)
    cap = rng.choice([1, 4, 16, 64])
    steps = flush_steps(batch, w, cap)
    out["flush"].append({"writers": w, "cap": cap, "batch": [[p, s, n] for (_, p), (s, n) in batch.items()],
                         "steps": [steps[(0, p)] for (_, p) in batch]})
# 2-ply expectimax values (scripts/search_bench.py) under random weights.
import scripts.search_bench as sb


class _T:
    features = f44
    scale = 1000
    w = {}


sb.T = _T
out["search"] = []
for b in boards[:40]:
    if not any(slide(b, m)[0] != b for m in MOVES) or sum(1 for e in b if e == 0) > 10:
        continue
    vals, need = {}, set()
    for m in MOVES:
        after, gain = slide(b, m)
        if after != b:
            vals[m] = gain + sb.chance(after, 1, need)
    out["search"].append({"board": b, "values": vals})
    if len(out["search"]) >= 20:
        break
# weights for every pattern those searches touch, drawn after the fact and re-evaluated
all_feats = set()
for case in out["search"]:
    for m in MOVES:
        after, gain = slide(case["board"], m)
        if after != case["board"]:
            sb.chance(after, 1, all_feats)
_T.w = {f: rng.randrange(-20000, 20000) for f in sorted(all_feats) if rng.random() < 0.8}
for case in out["search"]:
    for m in list(case["values"]):
        after, gain = slide(case["board"], m)
        case["values"][m] = gain + sb.chance(after, 1, set())
out["search_weights"] = [[t, p, w] for (t, p), w in sorted(_T.w.items())]
# 3-ply values for a few sparse boards (Python is slow at depth 3), same weights
# (features not in search_weights weigh 0 on both sides).
out["search3"] = []
for case in out["search"]:
    if sum(1 for e in case["board"] if e == 0) <= 5 and len(out["search3"]) < 4:
        vals = {}
        for m in MOVES:
            after, gain = slide(case["board"], m)
            if after != case["board"]:
                vals[m] = gain + sb.chance(after, 2, set())
        out["search3"].append({"board": case["board"], "values": vals})
for s in [0, 1e-6, 1e-5, 1.2e-5, 5e-4, 1e-3, 0.0123, 0.5, 3.0, 100.0]:
    out["lat"].append([s, lat_index(s)])
print(json.dumps(out))
