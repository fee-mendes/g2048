"""Board canonicalization under the 8 symmetries of the square.

A 2048 board and its rotations / mirror images are strategically identical, so
we store them under one key: the lexicographically smallest of the 8 encodings.

Moves must be carried through the same symmetry. If board B maps to canonical
board C via symmetry s, then playing move m on B corresponds to playing
MOVE_MAP[s][m] on C. `to_canonical` / `to_real` do that translation, and
tests/test_canonical.py checks it against the game rules for every symmetry.
"""

from .game2048 import slide

_HEX = "0123456789abcdef"


def _rot(r, c):  # 90 degrees clockwise
    return c, 3 - r


def _flip(r, c):  # mirror left <-> right
    return r, 3 - c


def _make_syms():
    syms = []
    for flip in (False, True):
        for k in range(4):
            def f(r, c, k=k, flip=flip):
                if flip:
                    r, c = _flip(r, c)
                for _ in range(k):
                    r, c = _rot(r, c)
                return r, c
            syms.append(f)
    return syms


_SYM_FNS = _make_syms()

# PERMS[s][i] = index in the original board of the cell that lands at position i.
PERMS = []
for _f in _SYM_FNS:
    _perm = [0] * 16
    for _r in range(4):
        for _c in range(4):
            _nr, _nc = _f(_r, _c)
            _perm[_nr * 4 + _nc] = _r * 4 + _c
    PERMS.append(tuple(_perm))

_DIRS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
_BY_DIR = {v: k for k, v in _DIRS.items()}

# MOVE_MAP[s][real_move] = canonical_move; INV_MOVE_MAP is the reverse.
MOVE_MAP, INV_MOVE_MAP = [], []
for _f in _SYM_FNS:
    _m = {}
    for _mv, (_dr, _dc) in _DIRS.items():
        a = _f(1, 1)
        b = _f(1 + _dr, 1 + _dc)
        _m[_mv] = _BY_DIR[(b[0] - a[0], b[1] - a[1])]
    MOVE_MAP.append(_m)
    INV_MOVE_MAP.append({v: k for k, v in _m.items()})


def transform(board, sym):
    """The board as seen through symmetry `sym`."""
    p = PERMS[sym]
    return [board[i] for i in p]


def _encode(cells):
    return "".join(_HEX[e if e < 16 else 15] for e in cells)


# Key modes. "exact" is the default. The coarse modes trade precision for reuse:
#   rel<N>: keep only the N largest exponent levels relative to the max tile;
#           smaller non-empty tiles collapse to "1". Keeps the shape of the big
#           tiles (what strategy is about) and forgets the small-tile noise.
#   <mode>m: any mode plus 4 flags saying which canonical moves merge tiles, so
#            the key keeps the tactical information the coarse cells throw away.
def _cells(board, mode):
    if mode.endswith("m"):
        mode = mode[:-1]
    if mode == "exact":
        return board
    if mode.startswith("rel"):
        depth = int(mode[3:])
        floor = max(board) - depth
        return [0 if e == 0 else (1 if e <= floor else e - floor + 1) for e in board]
    raise ValueError("unknown KEY_MODE %r" % mode)


def canonical(board, mode="exact"):
    """Return (key, sym): the canonical key and the symmetry that produces it.

    Ties (symmetric boards) resolve to the lowest symmetry index, so the same
    real board always maps the same way.
    """
    cells = _cells(board, mode)
    if mode.endswith("m"):
        merges = {m: "1" if slide(board, m)[1] else "0" for m in "UDLR"}
    best, best_s = None, 0
    for s, p in enumerate(PERMS):
        k = "".join(_HEX[cells[i] if cells[i] < 16 else 15] for i in p)
        if mode.endswith("m"):
            inv = INV_MOVE_MAP[s]
            k += "/" + merges[inv["U"]] + merges[inv["D"]] + merges[inv["L"]] + merges[inv["R"]]
        if best is None or k < best:
            best, best_s = k, s
    return best, best_s


def to_canonical(move, sym):
    """Real-orientation move -> canonical-orientation move."""
    return MOVE_MAP[sym][move]


def to_real(cmove, sym):
    """Canonical-orientation move -> real-orientation move."""
    return INV_MOVE_MAP[sym][cmove]
