"""Can Laya tell when the fast 1-ply move might be a mistake (so deeper search is worth it)?

    worker-rs/target/release/train dump-escalate --weights models/t46_s1.bin --boards 20000
    python -m scripts.laya_escalate --data models/escalate.jsonl

For each board: regret = 3-ply value of 3-ply's move - 3-ply value of the 1-ply move
(what trusting System 1 costs here). A switch ranks boards by "escalate here"; with a
budget of escalating on q% of moves, it avoids the regret of the boards it escalates.
Compared at 10/20/30%: oracle, random, fewest empty cells, closest 1-ply top two, a
combination of both rules, and Laya (head-only trained, yes/no question over the board
summary, the moves' facts and System 1's own margin).
"""
import argparse
import random
import time

from scripts.laya_2048 import Head, describe, situation

BUDGETS = (0.1, 0.2, 0.3)


def prepare(rows):
    out = []
    for r in rows:
        o = r["options"]
        v1 = sorted((x["v1"] for x in o), reverse=True)
        b1 = max(o, key=lambda x: x["v1"])
        bd = max(o, key=lambda x: x["vdeep"])
        margin = v1[0] - v1[1]
        out.append({**r, "regret": bd["vdeep"] - b1["vdeep"], "margin": margin,
                    "rel_margin": margin / max(1.0, abs(v1[0])), "empty": sum(1 for e in r["board"] if e == 0),
                    "fast": b1["move"]})
    return out


def capture(rows, scores):
    """Share of total regret avoided when escalating the top-q boards by score."""
    total = sum(r["regret"] for r in rows) or 1.0
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    res = []
    for q in BUDGETS:
        k = int(q * len(rows))
        res.append(100 * sum(rows[i]["regret"] for i in order[:k]) / total)
    return res


def text(r):
    moves = "; ".join(describe(o["move"], o["facts"]) for o in r["options"])
    return (situation(r["board"], r["score"]) + f" Candidate moves: {moves}. The fast player prefers slide "
            f"{ {'U': 'up', 'D': 'down', 'L': 'left', 'R': 'right'}[r['fast']] }, ahead of its next best move "
            f"by {r['margin']:.0f} points ({100 * r['rel_margin']:.2f}% of its value).")


QUESTION = [{"move": "yes", "facts": None}, {"move": "no", "facts": None}]


def question():
    return {"type": "choice", "instructions": "Could the fast player's move be a mistake here, "
                                              "so that searching deeper is worth it?",
            "criteria": {"yes": "risky position: search deeper before moving",
                         "no": "routine position: the fast move is fine"}}


def main(a):
    random.seed(0)
    import json
    rows = prepare([json.loads(l) for l in open(a.data)])
    random.shuffle(rows)
    test, train = rows[:a.test], rows[a.test:]
    thr = sorted(r["regret"] for r in train)[int((1 - a.positive) * len(train))]
    print(f"{len(train)} train / {len(test)} test boards; label 'yes' = regret > {thr:.0f} "
          f"(top {100 * a.positive:.0f}% of training boards)", flush=True)
    rng = random.Random(1)
    res = {
        "oracle (true regret)": capture(test, [r["regret"] for r in test]),
        "random": capture(test, [rng.random() for _ in test]),
        "fewest empty cells": capture(test, [-r["empty"] for r in test]),
        "closest top two (1-ply)": capture(test, [-r["rel_margin"] for r in test]),
        "both rules (rank sum)": None,
    }
    re = sorted(range(len(test)), key=lambda i: -test[i]["empty"])
    rm = sorted(range(len(test)), key=lambda i: test[i]["rel_margin"])
    rank = [0] * len(test)
    for k, i in enumerate(re):
        rank[i] += k
    for k, i in enumerate(rm):
        rank[i] += len(test) - k
    res["both rules (rank sum)"] = capture(test, rank)

    h = Head(a.model, a.lr)
    q = question()
    internal = {"move": h.agent._to_internal(q)}

    def enc(r, label=None):
        it = h.agent._encode_state(text(r), ["move"], internal)[0]
        if label is not None:
            it["target"] = [1.0, 0.0] if label else [0.0, 1.0]
        return it

    t0 = time.time()
    train_items = [enc(r, r["regret"] > thr) for r in train]
    test_items = [enc(r) for r in test]
    print(f"encoded in {time.time() - t0:.0f}s; tokens per board ~{len(test_items[0]['ids'])}", flush=True)
    import torch
    p_yes = lambda: [torch.softmax(torch.tensor(l), -1)[0].item() for l in h.logits(test_items)]  # noqa: E731
    res["Laya zero-shot"] = capture(test, p_yes())
    h.train(train_items, a.epochs, log=lambda m: print(m, flush=True))
    res["Laya trained (head only)"] = capture(test, p_yes())
    print(f"\n{'switch':<28} " + " ".join(f"{'escalate ' + str(int(100 * q)) + '%':>13}" for q in BUDGETS))
    for name, v in res.items():
        print(f"{name:<28} " + " ".join(f"{x:12.1f}%" for x in v))
    print("(share of the total regret of trusting 1-ply that the switch avoids)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="models/escalate.jsonl")
    ap.add_argument("--model", default="convaiinnovations/laya")
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--positive", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    main(ap.parse_args())
