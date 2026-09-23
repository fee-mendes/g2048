from engine.game2048 import Game, legal_moves, slide


def b(rows):
    """Build an exponent board from 4 rows of tile values."""
    out = []
    for row in rows:
        for v in row:
            out.append(v.bit_length() - 1 if v else 0)
    return out


def test_merge_left():
    board = b([[2, 2, 4, 4], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    new, gain = slide(board, "L")
    assert new == b([[4, 8, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    assert gain == 12


def test_single_merge_per_tile():
    board = b([[2, 2, 2, 2], [4, 4, 4, 0], [0] * 4, [0] * 4])
    new, gain = slide(board, "R")
    assert new == b([[0, 0, 4, 4], [0, 0, 4, 8], [0] * 4, [0] * 4])
    assert gain == 8 + 8


def test_up_and_down():
    board = b([[2, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0]])
    assert slide(board, "U") == (b([[4, 0, 0, 0], [4, 0, 0, 0], [0] * 4, [0] * 4]), 4)
    assert slide(board, "D") == (b([[0] * 4, [0] * 4, [4, 0, 0, 0], [4, 0, 0, 0]]), 4)


def test_no_move_is_illegal():
    board = b([[2, 4, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    assert "L" not in legal_moves(board)
    assert "U" not in legal_moves(board)
    g = Game(board=board)
    assert g.play("L") == (0, False)
    assert g.turns == 0


def test_game_over():
    board = b([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    assert Game(board=board).is_over()


def test_spawn_distribution_and_seed():
    g1, g2 = Game(seed=7), Game(seed=7)
    assert g1.board == g2.board
    assert sum(1 for e in g1.board if e) == 2
    g = Game(seed=1)
    fours = twos = 0
    for _ in range(20000):
        g.board = [0] * 16
        g.spawn()
        e = max(g.board)
        fours += e == 2
        twos += e == 1
    assert 0.08 < fours / (fours + twos) < 0.12


def test_play_spawns_and_scores():
    g = Game(seed=3, board=b([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4]))
    gain, moved = g.play("L")
    assert moved and gain == 4 and g.score == 4
    assert sum(1 for e in g.board if e) == 2
