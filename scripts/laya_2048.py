"""Laya plays 2048 the way Laya plays Tetris: the engine describes each legal move with
computed facts, Laya picks one, and only Laya's decision head is trained (encoder frozen),
on soft labels from a strong teacher's value for each move.

    worker-rs/target/release/train dump-laya --weights models/teacher.bin --depth 2 --boards 20000
    python -m scripts.laya_2048 train --data models/laya_2048.jsonl --out models/laya-2048-head
    python -m scripts.laya_2048 play --model models/laya-2048-head --games 20

(cf. huggingface.co/leehack/laya-tetris-head: placements described by lines cleared,
holes, height and bumpiness; head-only fine-tune on softmax(heuristic / 0.3).)
"""
import argparse
import glob
import json
import os
import random
import shutil
import statistics
import time
from collections import Counter

from engine.game2048 import MOVES, Game, slide

NAMES = {"U": "up", "D": "down", "L": "left", "R": "right"}
INSTRUCTIONS = "Which move is best in 2048? Prefer moves that keep the board open, ordered and mergeable."


def facts(after, gain):
    """Engine-computed facts about the board a move produces (same as worker-rs train.rs)."""
    empty = sum(1 for e in after if e == 0)
    top = max(after)
    corner = any(after[i] == top for i in (0, 3, 12, 15))
    merges = mono = 0
    for r in range(4):
        inc = dec = 0
        for c in range(3):
            a, b = after[4 * r + c], after[4 * r + c + 1]
            merges += a != 0 and a == b
            inc += a <= b
            dec += a >= b
        mono += max(inc, dec)
    for c in range(4):
        inc = dec = 0
        for r in range(3):
            a, b = after[4 * r + c], after[4 * (r + 1) + c]
            merges += a != 0 and a == b
            inc += a <= b
            dec += a >= b
        mono += max(inc, dec)
    return {"points": gain, "empty": empty, "merges": merges, "corner": corner, "monotonic": mono,
            "max_tile": 1 << top}


def describe(move, f):
    return (f"slide {NAMES[move]}: scores {f['points']} points, leaves {f['empty']} empty cells, "
            f"{f['merges']} merges available next, largest tile {f['max_tile']} "
            f"{'stays in a corner' if f['corner'] else 'not in a corner'}, orderliness {f['monotonic']} of 24")


def situation(board, score):
    top = 1 << max(board)
    return (f"2048 game, score {score}, largest tile {top}, "
            f"{sum(1 for e in board if e == 0)} empty cells.")


def question(options):
    return {"type": "choice", "instructions": INSTRUCTIONS,
            "criteria": {o["move"]: describe(o["move"], o["facts"]) for o in options}}


def soft_targets(options, temp):
    """softmax of the teacher's values; temperature = temp x this board's spread between its
    best and worst move (values are large and close, so a fixed scale would be ~uniform)."""
    import math
    vs = [o["value"] for o in options]
    top = max(vs)
    t = max(1e-3, temp * (top - min(vs)))
    ex = [math.exp((v - top) / t) for v in vs]
    z = sum(ex)
    return [e / z for e in ex]


class Head:
    def __init__(self, model, lr=3e-4):
        import laya
        import torch
        self.torch = torch
        self.agent = laya.load(model)
        self.model, self.dev = self.agent.model, self.agent.device
        for n, p in self.model.named_parameters():  # Tetris recipe: head, type_emb, scorer only
            p.requires_grad_(n.startswith(("head.", "type_emb.", "scorer.")))
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                     lr=lr, weight_decay=0.01)

    def encode(self, state, options, target=None):
        internal = {"move": self.agent._to_internal(question(options))}
        it = self.agent._encode_state(state, ["move"], internal)[0]
        if target is not None:
            it["target"] = target
        return it

    def _collate(self, chunk):
        from laya.common import collate_items
        b = collate_items([[it] for it in chunk], self.agent.tok.pad_token_id)
        keys = ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")
        return {k: b[k].to(self.dev) for k in keys}, b.get("target")

    def logits(self, items):
        self.model.eval()
        out = []
        with self.torch.no_grad():
            for s in range(0, len(items), 32):
                x, _ = self._collate(items[s:s + 32])
                lg, _ = self.model(**x)
                out += [row[:len(items[s + i]["markers"])].tolist() for i, row in enumerate(lg)]
        return out

    def train(self, items, epochs, batch=32, warmup=100, log=print):
        import math
        steps = epochs * math.ceil(len(items) / batch)
        done, run, t0 = 0, 0.0, time.time()
        for _ in range(epochs):
            random.shuffle(items)
            for s in range(0, len(items), batch):
                self.model.train()
                self.model.encoder.eval()  # frozen: no dropout either
                lr = min(1.0, (done + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * done / steps))
                for g in self.opt.param_groups:
                    g["lr"] = g.get("initial_lr", g.setdefault("initial_lr", g["lr"])) * lr
                x, target = self._collate(items[s:s + batch])
                lg, _ = self.model(**x)
                logp = self.torch.log_softmax(lg, -1)
                tgt = target.to(self.dev)
                loss = -(tgt * logp.masked_fill(tgt == 0, 0)).sum(-1).mean()  # soft cross-entropy
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                done += 1
                run += loss.item()
                if done % 100 == 0:
                    log(f"step {done}/{steps} loss {run / 100:.3f} ({time.time() - t0:.0f}s)")
                    run = 0.0
        self.model.eval()

    def save(self, out):
        from safetensors.torch import save_file
        snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--convaiinnovations--laya/snapshots/*/"))[0]
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(snap, out, symlinks=False, ignore=shutil.ignore_patterns("model.safetensors"))
        cfg_path = os.path.join(out, "rl_agent_config.json")
        cfg = json.load(open(cfg_path))
        clamp = lambda t: min(5.0, max(0.5, float(t)))  # noqa: E731
        cfg["temperature"] = [clamp(t) for t in cfg.get("temperature", [])]
        cfg["temperature_by_options"] = {k: clamp(v) for k, v in cfg.get("temperature_by_options", {}).items()}
        json.dump(cfg, open(cfg_path, "w"))
        w = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()).contiguous()
             for k, v in self.model.state_dict().items()}
        save_file(w, os.path.join(out, "model.safetensors"))


def load_rows(path, check=200):
    rows = [json.loads(line) for line in open(path)]
    # the Python facts must describe moves exactly like the Rust export
    for r in rows[:check]:
        for o in r["options"]:
            after, gain = slide(r["board"], o["move"])
            assert facts(after, gain) == o["facts"], (r["board"], o)
    return rows


def cmd_train(a):
    random.seed(0)
    rows = load_rows(a.data)
    random.shuffle(rows)
    held, train = rows[:a.holdout], rows[a.holdout:]
    h = Head(a.model, a.lr)
    enc = lambda r: h.encode(situation(r["board"], r["score"]), r["options"],  # noqa: E731
                             soft_targets(r["options"], a.temp))
    t0 = time.time()
    train_items, held_items = [enc(r) for r in train], [enc(r) for r in held]
    print(f"{len(train_items)} train / {len(held_items)} held-out boards encoded ({time.time() - t0:.0f}s)", flush=True)

    def agreement():
        lg = h.logits(held_items)
        best = [max(range(len(r["options"])), key=lambda i: r["options"][i]["value"]) for r in held]
        return sum(max(range(len(l)), key=l.__getitem__) == b for l, b in zip(lg, best)) / len(held)

    print(f"agreement with the teacher's move before training: {agreement():.1%}", flush=True)
    h.train(train_items, a.epochs, log=lambda m: print(m, flush=True))
    print(f"agreement with the teacher's move after training: {agreement():.1%}", flush=True)
    h.save(a.out)
    print(f"saved {a.out}")


def cmd_play(a):
    """Laya plays whole games alone (lockstep, batched), same seeds as the Rust evaluator."""
    h = Head(a.model)
    games = [Game(seed=1_000_000 + i) for i in range(a.games)]
    t0, decisions = time.time(), 0
    while True:
        active = [g for g in games if not g.is_over()]
        if not active:
            break
        items, opts_all = [], []
        for g in active:
            opts = []
            for m in MOVES:
                after, gain = slide(g.board, m)
                if after != g.board:
                    opts.append({"move": m, "facts": facts(after, gain)})
            opts_all.append(opts)
            items.append(h.encode(situation(g.board, g.score), opts))
        for g, opts, lg in zip(active, opts_all, h.logits(items)):
            g.play(opts[max(range(len(lg)), key=lg.__getitem__)]["move"])
        decisions += len(active)
    scores = [g.score for g in games]
    tiles = Counter(g.max_tile() for g in games)
    reach = lambda t: 100 * sum(c for k, c in tiles.items() if k >= t) / len(games)  # noqa: E731
    print(f"{a.model}: games={len(games)} avg={statistics.mean(scores):.0f} median={statistics.median(scores):.0f} "
          f"1024={reach(1024):.0f}% 2048={reach(2048):.0f}% 4096={reach(4096):.0f}% 8192={reach(8192):.0f}% "
          f"({1000 * (time.time() - t0) / decisions:.1f} ms per decision, batched)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="models/laya_2048.jsonl")
    t.add_argument("--model", default="convaiinnovations/laya")
    t.add_argument("--out", default="models/laya-2048-head")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--temp", type=float, default=0.25, help="soft label temperature, x each board's value spread")
    t.add_argument("--holdout", type=int, default=1000)
    p = sub.add_parser("play")
    p.add_argument("--model", default="models/laya-2048-head")
    p.add_argument("--games", type=int, default=20)
    a = ap.parse_args()
    {"train": cmd_train, "play": cmd_play}[a.cmd](a)
