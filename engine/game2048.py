"""2048 rules. Pure Python, no dependencies.

The board is 16 ints in row-major order holding log2 exponents:
0 = empty, 1 = tile 2, 2 = tile 4, ... 11 = tile 2048.
Exponents keep the hot paths (sliding, canonical keys) cheap; use
`tile_values()` when you need real tile numbers.
"""
import random

MOVES = ("U", "D", "L", "R")

# Cell indices of each line, ordered in the direction the tiles slide towards.
_LINES = {
    "L": [[r * 4 + c for c in range(4)] for r in range(4)],
    "R": [[r * 4 + c for c in (3, 2, 1, 0)] for r in range(4)],
    "U": [[r * 4 + c for r in range(4)] for c in range(4)],
    "D": [[r * 4 + c for r in (3, 2, 1, 0)] for c in range(4)],
}


def _slide_line(line):
    """Slide one line towards index 0. Returns (new_line, score_gain)."""
    tiles = [e for e in line if e]
    out, gain, i = [], 0, 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            e = tiles[i] + 1
            out.append(e)
            gain += 1 << e
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    out += [0] * (4 - len(out))
    return tuple(out), gain


# Every line with exponents <= 15 precomputed: 65536 entries, built once at import.
_TABLE = {}
for _n in range(1 << 16):
    _line = ((_n >> 12) & 15, (_n >> 8) & 15, (_n >> 4) & 15, _n & 15)
    _TABLE[_line] = _slide_line(_line)
del _n, _line


def slide(board, move):
    """Apply `move` to `board` without spawning. Returns (new_board, score_gain)."""
    new = list(board)
    gain = 0
    for idx in _LINES[move]:
        line = (board[idx[0]], board[idx[1]], board[idx[2]], board[idx[3]])
        res = _TABLE.get(line) or _slide_line(line)
        out, g = res
        gain += g
        new[idx[0]], new[idx[1]], new[idx[2]], new[idx[3]] = out
    return new, gain


def legal_moves(board):
    """Moves that change the board."""
    return [m for m in MOVES if slide(board, m)[0] != board]


class Game:
    def __init__(self, seed=None, board=None):
        self.rng = random.Random(seed)
        self.score = 0
        self.turns = 0
        if board is None:
            self.board = [0] * 16
            self.spawn()
            self.spawn()
        else:
            self.board = list(board)

    def spawn(self):
        """Place a 2 (90%) or 4 (10%) on a random empty cell."""
        empty = [i for i, e in enumerate(self.board) if e == 0]
        if empty:
            self.board[self.rng.choice(empty)] = 1 if self.rng.random() < 0.9 else 2

    def play(self, move):
        """Slide, and spawn a tile if anything moved. Returns (score_gain, moved)."""
        new, gain = slide(self.board, move)
        if new == self.board:
            return 0, False
        self.board = new
        self.score += gain
        self.turns += 1
        self.spawn()
        return gain, True

    def legal_moves(self):
        return legal_moves(self.board)

    def is_over(self):
        return not self.legal_moves()

    def max_tile(self):
        return 1 << max(self.board) if max(self.board) else 0

    def tile_values(self):
        """The board as 4 rows of real tile values (0 = empty)."""
        return [[(1 << e) if e else 0 for e in self.board[r * 4:r * 4 + 4]] for r in range(4)]
