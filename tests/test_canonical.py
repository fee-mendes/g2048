import random

import pytest

from engine.canonical import (MOVE_MAP, PERMS, canonical, to_canonical, to_real,
                              transform)
from engine.game2048 import MOVES, Game, legal_moves, slide


def random_boards(n, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        g = Game(seed=rng.random())
        for _ in range(rng.randrange(0, 200)):
            moves = g.legal_moves()
            if not moves:
                break
            g.play(rng.choice(moves))
        out.append(g.board)
    return out


BOARDS = random_boards(300)


def test_eight_distinct_symmetries():
    assert len(set(PERMS)) == 8
    for p in PERMS:
        assert sorted(p) == list(range(16))


def test_move_maps_are_bijections():
    for m in MOVE_MAP:
        assert sorted(m.values()) == sorted(MOVES)


@pytest.mark.parametrize("sym", range(8))
@pytest.mark.parametrize("move", MOVES)
def test_slide_commutes_with_symmetry(sym, move):
    # The core property: transforming then sliding with the mapped move equals
    # sliding then transforming. Checked for every symmetry x move.
    for b in BOARDS:
        after, gain = slide(b, move)
        t_after, t_gain = slide(transform(b, sym), to_canonical(move, sym))
        assert t_after == transform(after, sym)
        assert t_gain == gain


@pytest.mark.parametrize("sym", range(8))
@pytest.mark.parametrize("move", MOVES)
def test_move_round_trip(sym, move):
    assert to_real(to_canonical(move, sym), sym) == move


def test_canonical_is_invariant():
    for b in BOARDS:
        key, _ = canonical(b)
        for s in range(8):
            assert canonical(transform(b, s))[0] == key


def test_canonical_sym_reproduces_key():
    hexd = "0123456789abcdef"
    for b in BOARDS:
        key, s = canonical(b)
        assert "".join(hexd[e] for e in transform(b, s)) == key


def test_real_move_from_canonical_move_has_same_effect():
    # What the runner does: pick a move in canonical orientation, play it in
    # real orientation. The result must be the canonical-orientation result.
    for b in BOARDS:
        _, s = canonical(b)
        cb = transform(b, s)
        for cm in MOVES:
            real_after, _ = slide(b, to_real(cm, s))
            assert transform(real_after, s) == slide(cb, cm)[0]


def test_legal_moves_map_through_symmetry():
    for b in BOARDS:
        _, s = canonical(b)
        real = {to_canonical(m, s) for m in legal_moves(b)}
        assert real == set(legal_moves(transform(b, s)))


def test_coarse_key_is_invariant():
    for b in BOARDS:
        key, _ = canonical(b, "rel6")
        for s in range(8):
            assert canonical(transform(b, s), "rel6")[0] == key


@pytest.mark.parametrize("mode", ["rel1", "rel2m", "exactm"])
def test_coarse_modes_invariant_and_moves_consistent(mode):
    for b in BOARDS:
        key, s = canonical(b, mode)
        for t in range(8):
            assert canonical(transform(b, t), mode)[0] == key
        if mode.endswith("m"):
            flags = key.split("/")[1]
            cb = transform(b, s)
            assert flags == "".join("1" if slide(cb, m)[1] else "0" for m in "UDLR")
