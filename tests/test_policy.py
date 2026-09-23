import asyncio
import random

from loop.decider import RandomDecider, laya_state
from loop.policy import Option, PolicyConfig, best_legal, choose

CFG = PolicyConfig(epsilon=0.05, ucb_c=0.1)


def test_nothing_known_asks_decider():
    opts = [Option("U", 4), Option("L", 0)]
    assert choose(opts, random.Random(0), CFG) == (None, "laya")


def test_only_offered_moves_are_returned():
    rng = random.Random(1)
    opts = [Option("U", 0, 10, 5000), Option("L", 8, 3, 100)]
    for _ in range(2000):
        m, path = choose(opts, rng, CFG)
        assert m in ("U", "L") and path in ("memory", "explore")


def test_single_draw_explore_rate():
    rng = random.Random(2)
    opts = [Option("U", 0, 100, 100000), Option("L", 0, 100, 50000)]
    paths = [choose(opts, rng, CFG)[1] for _ in range(20000)]
    assert 0.04 < paths.count("explore") / len(paths) < 0.06
    assert "laya" not in paths


def test_exploits_better_afterstate():
    opts = [Option("U", 0, 500, 500 * 3000), Option("L", 0, 500, 500 * 1000)]
    assert choose(opts, random.Random(3), PolicyConfig(epsilon=0))[0] == "U"


def test_immediate_gain_counts():
    # Same future value; the move that merges now is worth more.
    opts = [Option("U", 0, 500, 500 * 1000), Option("L", 64, 500, 500 * 1000)]
    assert choose(opts, random.Random(4), PolicyConfig(epsilon=0))[0] == "L"


def test_unseen_afterstate_gets_tried_when_values_are_close():
    opts = [Option("U", 0, 50, 50 * 1000), Option("L", 0, 0, 0)]
    # Unseen value is 0, but its exploration bonus is the largest; with a big c it wins.
    assert choose(opts, random.Random(5), PolicyConfig(epsilon=0, ucb_c=2.0))[0] == "L"


def test_explore_picks_least_played():
    opts = [Option("U", 0, 50, 1), Option("L", 0, 2, 1), Option("R", 0, 50, 1)]
    rng = random.Random(6)
    cfg = PolicyConfig(epsilon=1.0)
    assert {choose(opts, rng, cfg)[0] for _ in range(50)} == {"L"}


def test_option_value():
    assert Option("U", 8, 4, 400).value == 108
    assert Option("U", 8).value == 8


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
