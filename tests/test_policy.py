import asyncio
import random

from engine.canonical import transform
from engine.game2048 import Game
from engine.ntuple import Features
from loop.decider import RandomDecider, laya_state
from loop.policy import (Option, PolicyConfig, best_legal, choose, coverage, td_increments,
                         value)

CFG = PolicyConfig()


def test_new_memory_asks_decider():
    opts = [Option("U", 4, 0.0, 0.1), Option("L", 0, 0.0, 0.3)]
    assert choose(opts, random.Random(0), CFG) == (None, "laya")


def test_greedy_on_gain_plus_value():
    opts = [Option("U", 0, 900.0, 1.0), Option("L", 64, 850.0, 1.0), Option("R", 0, 100.0, 1.0)]
    assert choose(opts, random.Random(1), CFG) == ("L", "memory")


def test_explore_rate():
    rng = random.Random(2)
    cfg = PolicyConfig(epsilon=0.05)
    opts = [Option("U", 0, 10.0, 1.0), Option("L", 0, 5.0, 1.0)]
    paths = [choose(opts, rng, cfg)[1] for _ in range(20000)]
    assert 0.04 < paths.count("explore") / len(paths) < 0.06


def test_value_and_coverage():
    w = {(0, 1): 2500, (1, 7): -500}
    feats = [(0, 1), (1, 7), (2, 3), (0, 1)]
    assert value(feats, w, 1000) == 4.5
    assert coverage(feats, w) == 0.75


def test_td_increments_move_value_toward_target():
    f = Features()
    board = Game(seed=3).board
    feats = f(board)
    w = {}
    for _ in range(200):
        v = value(feats, w, CFG.scale)
        for k, d in td_increments(feats, v, 100.0, f.count, PolicyConfig(alpha=0.5)).items():
            w[k] = w.get(k, 0) + d
    assert abs(value(feats, w, CFG.scale) - 100.0) < 1.0


def test_td_increments_count_repeated_patterns():
    inc = td_increments([(0, 5), (0, 5), (1, 2)], 0.0, 30.0, 3, PolicyConfig(alpha=1.0))
    assert inc == {(0, 5): 20000, (1, 2): 10000}


def test_td_increments_zero_step_is_empty():
    assert td_increments([(0, 1)], 1.0, 1.0, 1, CFG) == {}


def test_ntuple_value_is_symmetry_invariant():
    f = Features()
    rng = random.Random(4)
    w = {}
    g = Game(seed=5)
    for _ in range(40):
        g.play(rng.choice(g.legal_moves()))
    for feat in f(g.board):
        w.setdefault(feat, rng.randrange(-5000, 5000))
    v = value(f(g.board), w, 1000)
    for s in range(8):
        assert value(f(transform(g.board, s)), w, 1000) == v


def test_feature_count_and_packing():
    f = Features("4x4")
    assert f.count == 32
    feats = f([1, 2, 3, 4] + [0] * 12)
    assert (0, 0x1234) in feats and (0, 0x4321) in feats


def test_best_legal_skips_illegal_top_choice():
    assert best_legal({"D": .9, "U": .06, "L": .04}, ["U", "L"]) == "U"


def test_laya_state_shape():
    s = laya_state([1, 0, 0, 0, 2, 11] + [0] * 10)
    assert s["board"][0] == [2, 0, 0, 0]
    assert s["board"][1][:2] == [4, 2048]
    assert s["max_tile"] == 2048 and s["empty_cells"] == 13


def test_random_decider_legal():
    d = RandomDecider()
    m, conf, probs = asyncio.run(d.decide([0] * 16, ["L", "R"]))
    assert m in ("L", "R")


def test_flush_steps_average_and_split_by_local_touches():
    from loop.memory import flush_steps
    batch = {(0, 1): [600, 1],      # touched once: likely rare, full averaged step
             (0, 2): [1200, 3],     # 3 touches: average 400, split across 3 writers
             (0, 3): [8000, 20]}    # popular: average 400, split across all 6 writers
    assert flush_steps(batch, 6, cap=1) == {(0, 1): 600, (0, 2): 133, (0, 3): 67}
    # counted min(touches, cap) times: 3 touches -> x3; 20 touches, cap 16 -> x16
    assert flush_steps(batch, 6, cap=16) == {(0, 1): 600, (0, 2): 400, (0, 3): 1067}


def test_position_encoding_round_trip_and_symmetry():
    from engine.positions import decode, encode, position_key
    rng = random.Random(9)
    g = Game(seed=11)
    for _ in range(60):
        g.play(rng.choice(g.legal_moves()))
    assert decode(encode(g.board)) == g.board
    assert encode([15] * 16) == -1 and decode(-1) == [15] * 16
    key, _ = position_key(g.board)
    for s in range(8):
        assert position_key(transform(g.board, s))[0] == key


def test_laya_live_examples_compare_with_stage_average():
    from engine.positions import encode
    from loop.laya_live import build_examples, stage
    early = [1, 1] + [0] * 14                        # tile sum 4 -> stage 2
    late = [11, 10] + [0] * 14                       # tile sum 3072 -> stage 11
    assert stage(early) == 2 and stage(late) == 11
    rows = [(encode(early), 0, 2, 2000),             # up: avg 1000
            (encode(early), 1, 2, 200),              # right: avg 100 (stage avg 550) -> avoid
            (encode(late), 3, 1, 50)]                # the only late row: equals its average -> prefer
    ex = {(tuple(c), m): s for c, m, s in build_examples(rows)}
    assert ex[(tuple(early), "U")] == 1
    assert ex[(tuple(early), "R")] == -1
    assert ex[(tuple(late), "L")] == 1
