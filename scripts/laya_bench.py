"""How well does Laya play 2048 on its own (no memory), and does describing the
options help? All variants play the same seeded games in lockstep; Laya calls
are batched across games.

    python -m scripts.laya_bench --games 60

random         uniform legal move
greedy         most points now (ties: random)
laya_spec      the runner's prompt (loop/decider.py): raw board, "slide tiles up", ...
laya_facts     same question, plus per-move facts computed by code in the state
laya_options   per-move facts written into each option's description (one call per board)
teacher        the n-tuple memory itself (--teacher weights), for reference

--model points Laya at a fine-tuned checkpoint (scripts/distill.py).
"""
import argparse
import random
import statistics
import time
from collections import Counter

from engine.game2048 import MOVES, Game, slide
from loop.decider import QUESTIONS, laya_state
from loop.policy import best_legal

NAMES = {"U": "up", "D": "down", "L": "left", "R": "right"}


def facts(board):
    """Plain-language consequences of each move, computed by the game engine."""
    out = {}
    for m in MOVES:
        after, gain = slide(board, m)
        if after == board:
            out[m] = f"slide {NAMES[m]}: not possible, the board would not change"
            continue
        empty = sum(1 for e in after if e == 0)
        top = max(after)
        corner = any(after[i] == top for i in (0, 3, 12, 15))
        pairs = sum(1 for r in range(4) for c in range(3) if after[4 * r + c] and after[4 * r + c] == after[4 * r + c + 1])
        pairs += sum(1 for r in range(3) for c in range(4) if after[4 * r + c] and after[4 * r + c] == after[4 * r + c + 4])
        out[m] = (f"slide {NAMES[m]}: scores {gain} points, leaves {empty} empty cells, "
                  f"largest tile {'stays in a corner' if corner else 'is not in a corner'}, "
                  f"{pairs} merges available next")
    return out


INSTRUCTIONS = ("Which move is best in 2048? Good moves score points, keep many empty cells, "
                "keep the largest tile in a corner and leave merges for the next turn.")


def main(a):
    variants = a.variants.split(",")
    agent = None
    if any(v.startswith("laya") for v in variants):
        import laya
        agent = laya.load(a.model)
    teacher = None
    if "teacher" in variants:
        from scripts.distill import Teacher
        teacher = Teacher(a.teacher)
    seeds = [random.Random(1000 + i).random() for i in range(a.games)]
    print(f"model: {a.model}")
    print(f"{'variant':<13} {'avg':>6} {'median':>6} {'max tile 128 / 256 / 512 / 1024 / 2048':>41} "
          f"{'moves':>6} {'ms/board':>8} {'conf':>6}  move mix")
    for v in variants:
        rng = random.Random(0)
        games = [Game(seed=s) for s in seeds]
        mix, confs, laya_time, laya_n = Counter(), [], 0.0, 0
        while True:
            active = [g for g in games if not g.is_over()]
            if not active:
                break
            legal = [g.legal_moves() for g in active]
            if v == "random":
                picks = [rng.choice(lm) for lm in legal]
            elif v == "teacher":
                picks = [teacher.best(g.board) for g in active]
            elif v == "greedy":
                picks = [max(lm, key=lambda m: (slide(g.board, m)[1], rng.random())) for g, lm in zip(active, legal)]
            else:
                t = time.perf_counter()
                if v == "laya_spec":
                    res = agent.predict_batch([laya_state(g.board) for g in active], QUESTIONS)
                elif v == "laya_facts":
                    q = {"move": {**QUESTIONS["move"], "instructions": INSTRUCTIONS}}
                    states = [{**laya_state(g.board), "moves": facts(g.board)} for g in active]
                    res = agent.predict_batch(states, q)
                else:  # laya_options: the facts are the options themselves
                    res = [agent.predict(laya_state(g.board), {"move": {
                        "type": "choice", "instructions": INSTRUCTIONS, "criteria": facts(g.board)}})
                        for g in active]
                laya_time += time.perf_counter() - t
                laya_n += len(active)
                answers = [r["answers"]["move"] for r in res]
                confs += [x["confidence"] for x in answers]
                picks = [best_legal(x["probabilities"], lm) for x, lm in zip(answers, legal)]
            for g, m in zip(active, picks):
                mix[m] += 1
                g.play(m)
        scores = [g.score for g in games]
        tiles = Counter(g.max_tile() for g in games)
        dist = " / ".join(f"{100 * sum(c for t, c in tiles.items() if t >= x) / len(games):3.0f}%"
                          for x in (128, 256, 512, 1024, 2048))
        n_moves = sum(mix.values())
        mixs = " ".join(f"{m}:{100 * mix[m] / n_moves:.0f}%" for m in MOVES)
        ms = f"{1000 * laya_time / laya_n:8.1f}" if laya_n else f"{'–':>8}"
        conf = f"{statistics.mean(confs):6.3f}" if confs else f"{'–':>6}"
        print(f"{v:<13} {statistics.mean(scores):6.0f} {statistics.median(scores):6.0f} {dist:>41} "
              f"{n_moves / len(games):6.0f} {ms} {conf}  {mixs}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--variants", default="random,greedy,laya_spec,laya_facts,laya_options")
    ap.add_argument("--model", default="convaiinnovations/laya", help="Laya checkpoint (hub id or folder)")
    ap.add_argument("--teacher", default="models/teacher_4x4.pkl")
    main(ap.parse_args())
