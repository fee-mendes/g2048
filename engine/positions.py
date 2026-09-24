"""Whole-board position keys for the `positions` memory (MEMORY=positions).

A board is stored once for all its rotations and mirror images: the canonical
orientation (engine/canonical.py), packed 4 bits per cell into a signed 64-bit
integer (ScyllaDB bigint), cell 0 in the top bits. Exponents above 15 (tiles
above 32768) are capped. Moves are stored as a small enum, in canonical
orientation: 0 = up, 1 = right, 2 = down, 3 = left.
"""
from engine.canonical import canonical, transform

MOVE_TO_ENUM = {"U": 0, "R": 1, "D": 2, "L": 3}
ENUM_TO_MOVE = {v: k for k, v in MOVE_TO_ENUM.items()}


def encode(cells):
    """16 exponents -> signed 64-bit int."""
    v = 0
    for e in cells:
        v = (v << 4) | (e if e < 16 else 15)
    return v - (1 << 64) if v >= 1 << 63 else v


def decode(v):
    """Signed 64-bit int -> 16 exponents."""
    v &= (1 << 64) - 1
    return [(v >> (60 - 4 * i)) & 15 for i in range(16)]


def position_key(board):
    """(bigint key of the canonical board, symmetry that produced it)."""
    _, sym = canonical(board)
    return encode(transform(board, sym)), sym
