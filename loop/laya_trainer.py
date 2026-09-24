"""Keeps Laya learning from the positions table (MEMORY=positions), in rounds.

Started by the runner when LAYA_TRAIN=1 (the default in positions mode). Each round:
  1. samples up to LAYA_TRAIN_ROWS rows of g2048.positions from a random token onward;
  2. keeps the boards where at least two moves have recorded outcomes, labelled with the
     move that did best on average (so a board where Laya's move turned out worse than
     another recorded move becomes a correction);
  3. fine-tunes Laya on them for LAYA_TRAIN_STEPS steps, measuring agreement with the
     labels on held-out boards before and after;
  4. saves the checkpoint to LAYA_LIVE_DIR and tells the runner to hot-swap it in.

Progress is reported to the runner over HTTP (POST /api/laya), shown on the dashboard.
"""
import json
import logging
import os
import random
import time
import urllib.request

from cassandra.query import SimpleStatement

from engine.positions import ENUM_TO_MOVE, decode
from loop.laya_train import HUB_ID, LayaTrainer
from loop.memory import Memory

log = logging.getLogger("laya-trainer")


def env(name, default, cast=str):
    return cast(os.environ.get(name, default))


def report(**event):
    port = env("PORT", 8048, int)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/laya", data=json.dumps(event).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=5).read()
    except Exception as e:
        log.warning("could not report to the runner: %s", e)


def sample_examples(session, max_rows, min_moves=2):
    """(canonical board exponents, best move) for boards with >= min_moves recorded moves."""
    start = random.randint(-(1 << 63), (1 << 63) - 1)
    boards, read = {}, 0
    for where in ("token(board) >= %s", "token(board) < %s"):  # wrap around the ring
        stmt = SimpleStatement(f"SELECT board, move, plays, score FROM g2048.positions WHERE {where}",
                               fetch_size=5000)
        for r in session.execute(stmt, (start,)):
            if r.plays:
                boards.setdefault(r.board, {})[r.move] = r.score / r.plays
            read += 1
            if read >= max_rows:
                break
        if read >= max_rows:
            break
    examples = [(decode(b), ENUM_TO_MOVE[max(moves, key=moves.get)])
                for b, moves in boards.items() if len(moves) >= min_moves]
    return examples, read, len(boards)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("cassandra").setLevel(logging.WARNING)
    mem = Memory()
    mem.connect()
    model = env("LAYA_MODEL", HUB_ID)
    out = env("LAYA_LIVE_DIR", "models/laya-live")
    rows_per_round = env("LAYA_TRAIN_ROWS", 200000, int)
    steps = env("LAYA_TRAIN_STEPS", 200, int)
    min_examples = env("LAYA_TRAIN_MIN", 1000, int)
    trainer = LayaTrainer(model, device=os.environ.get("LAYA_DEVICE") or None,
                          lr=env("LAYA_TRAIN_LR", 2e-5, float))
    log.info("Laya trainer ready (%s on %s)", model, trainer.device)
    rnd = 0
    while True:
        examples, read, boards = sample_examples(mem.session, rows_per_round)
        if len(examples) < min_examples:
            report(event="waiting", examples=len(examples), boards=boards, need=min_examples)
            time.sleep(30)
            continue
        random.shuffle(examples)
        n_held = min(1000, len(examples) // 10)
        held, train = trainer.encode(examples[:n_held]), trainer.encode(examples[n_held:])
        before = trainer.accuracy(held)
        report(event="training", round=rnd + 1, examples=len(train), boards=boards, before=before, steps=steps)
        t0 = time.time()
        trainer.train(train, steps, warmup=50, decay=False, log_every=50, log=log.info)
        after = trainer.accuracy(held)
        rnd += 1
        trainer.save(out, {"round": rnd, "examples": len(train), "held_out_before": before,
                           "held_out_after": after, "steps_total": trainer.steps_done})
        log.info("round %d: %d examples, held-out agreement %.1f%% -> %.1f%% (%.0fs)",
                 rnd, len(train), 100 * before, 100 * after, time.time() - t0)
        report(event="checkpoint", round=rnd, path=out, examples=len(train), boards=boards,
               before=before, after=after, seconds=round(time.time() - t0))


if __name__ == "__main__":
    main()
