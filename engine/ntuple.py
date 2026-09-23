"""N-tuple features: a board described as many small cell patterns.

A tuple is a fixed set of cells (e.g. a row of 4, or a 2x2 square). Reading a
tuple on a board gives a pattern: the exact tile exponents in those cells.
Each tuple is read in all 8 symmetries of the board, so a board with 4 tuples
yields up to 32 (tuple, pattern) features. The value of a board is the sum of
the learned weights of its features.

Because the same weights are shared by every symmetry, V(board) is exactly
invariant under rotation and reflection, with no canonicalization step.
"""
from engine.canonical import PERMS

TUPLES = {
    # Two straight lines (outer, inner) and two 2x2 squares (corner, center).
    # Best measured trade-off: learns fast and has at most 4 x 16^4 rows.
    "4x4": [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 4, 5), (5, 6, 9, 10)],
    # Szubert & Jaskowski (2014): stronger eventually, ~20x more rows, slower to learn.
    "4x6": [(0, 1, 2, 3, 4, 5), (4, 5, 6, 7, 8, 9), (0, 1, 2, 4, 5, 6), (4, 5, 6, 8, 9, 10)],
}


class Features:
    """Precomputed cell indices for every (tuple, symmetry) pair."""

    def __init__(self, name="4x4"):
        self.name = name
        self.index = []
        for t, cells in enumerate(TUPLES[name]):
            seen = set()
            for p in PERMS:
                mapped = tuple(p[i] for i in cells)
                if mapped not in seen:  # a tuple can map onto itself
                    seen.add(mapped)
                    self.index.append((t, mapped))
        self.count = len(self.index)

    def __call__(self, board):
        """List of (tuple_id, pattern) features of a board. Patterns pack 4 bits per cell
        (exponents above 15, i.e. tiles above 32768, are capped)."""
        out = []
        for t, cells in self.index:
            v = 0
            for c in cells:
                e = board[c]
                v = (v << 4) | (e if e < 16 else 15)
            out.append((t, v))
        return out
