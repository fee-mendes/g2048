"""Distill the learned n-tuple memory into Laya: fine-tune Laya to pick the move
the memory would pick, from the runner's exact prompt (loop/decider.py).

    python -m scripts.distill dataset --teacher models/teacher_4x4.pkl --out models/distill.pkl
    python -m scripts.distill train --data models/distill.pkl --out models/laya-2048
    python -m scripts.laya_bench --model models/laya-2048 --variants random,greedy,laya_spec

The teacher is a set of n-tuple weights: saved by `scripts/sim_ntuple.py --save`,
or exported from the live ScyllaDB table with `export`:

    python -m scripts.distill export --out models/teacher_live.pkl

The `laya` package has no training API. This fine-tunes its PyTorch model directly
(encoder + decision head), with cross-entropy on the teacher's move over the four
option markers, and writes a checkpoint folder that `laya.load(path)` accepts
(LAYA_MODEL=models/laya-2048 for the runner).
"""
import argparse
import os
import pickle
import random
import time

from engine.game2048 import MOVES, Game, slide
from engine.ntuple import Features
from loop.laya_train import HUB_ID


class Teacher:
    def __init__(self, path):
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        self.w, self.scale = d["weights"], d["scale"]
        self.features = Features(d["tuples"])

    def values(self, board):
        """{legal move: points now + learned value of its afterstate}."""
        out = {}
        for m in MOVES:
            after, gain = slide(board, m)
            if after != board:
                out[m] = gain + sum(self.w.get(f, 0) for f in self.features(after)) / self.scale
        return out

    def best(self, board):
        v = self.values(board)
        return max(v, key=v.get) if v else None


def cmd_export(a):
    """Teacher weights from the live g2048.ntuple table (what the runner learned)."""
    from loop.memory import Memory
    m = Memory()
    m.connect()
    w = {(r.tuple, r.pattern): r.weight for r in m.session.execute("SELECT tuple, pattern, weight FROM ntuple")}
    m.close()
    with open(a.out, "wb") as fh:
        pickle.dump({"tuples": os.environ.get("TUPLES", "4x4"), "scale": int(os.environ.get("WEIGHT_SCALE", "1000")),
                     "weights": w}, fh)
    print(f"exported {len(w)} weights to {a.out}")


def cmd_dataset(a):
    """Boards visited by teacher-driven games (with some random moves for coverage),
    each labelled with the teacher's best move. Every `--stride`-th board is kept."""
    t = Teacher(a.teacher)
    rng = random.Random(a.seed)
    rows, scores, t0 = [], [], time.time()
    while len(rows) < a.samples:
        g = Game(seed=rng.random())
        i = 0
        while True:
            best = t.best(g.board)
            if best is None:
                break
            if i % a.stride == 0:
                rows.append((list(g.board), best))
            move = rng.choice(g.legal_moves()) if rng.random() < a.epsilon else best
            g.play(move)
            i += 1
        scores.append(g.score)
    rng.shuffle(rows)
    rows = rows[:a.samples]
    with open(a.out, "wb") as fh:
        pickle.dump(rows, fh)
    mix = {m: sum(1 for _, b in rows if b == m) for m in MOVES}
    print(f"{len(rows)} boards from {len(scores)} games (teacher avg score {sum(scores) / len(scores):.0f}, "
          f"epsilon {a.epsilon}); label mix {mix}; {time.time() - t0:.0f}s")


def cmd_train(a):
    from loop.laya_train import LayaTrainer
    random.seed(a.seed)
    t = LayaTrainer(HUB_ID, device=a.device, lr=a.lr, batch=a.batch, seed=a.seed)
    with open(a.data, "rb") as fh:
        rows = pickle.load(fh)
    held, train = t.encode(rows[:a.holdout]), t.encode(rows[a.holdout:])
    print(f"{len(train)} train / {len(held)} held-out boards on {t.device}", flush=True)
    print(f"held-out agreement with the teacher before training: {t.accuracy(held):.1%}", flush=True)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    t.train(train, steps, warmup=a.warmup, decay=True, log_every=a.log_every,
            log=lambda m: print(m, flush=True))
    acc = t.accuracy(held)
    print(f"held-out agreement with the teacher after training: {acc:.1%}", flush=True)
    t.save(a.out, {"teacher_data": a.data, "samples": len(train), "epochs": a.epochs, "lr": a.lr,
                   "held_out_agreement": acc})
    print(f"saved fine-tuned checkpoint to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--out", default="models/teacher_live.pkl")
    d = sub.add_parser("dataset")
    d.add_argument("--teacher", default="models/teacher_4x4.pkl")
    d.add_argument("--out", default="models/distill.pkl")
    d.add_argument("--samples", type=int, default=40000)
    d.add_argument("--stride", type=int, default=3)
    d.add_argument("--epsilon", type=float, default=0.1)
    d.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--data", default="models/distill.pkl")
    t.add_argument("--out", default="models/laya-2048")
    t.add_argument("--device", default=None)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--holdout", type=int, default=2000)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"export": cmd_export, "dataset": cmd_dataset, "train": cmd_train}[a.cmd](a)
