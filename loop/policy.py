"""Move selection and learning. Pure functions: no I/O, easy to test and reuse.

The memory is an n-tuple network (engine/ntuple.py): the value of a board is the
sum of learned weights of its cell patterns. Each turn, every legal move m is
an option: gain (points it scores now) and value = V(afterstate), where the
afterstate is the board right after the move, before the random tile.

  one draw r:
    r < EPSILON                     -> random legal move               path=explore
    otherwise                       -> argmax gain + value             path=memory

With empty memory every value is 0, so play starts out greedy on points scored.

Learning is TD(0) on afterstates: after choosing the next move, the previous
afterstate's value is moved toward what followed, gain' + V(afterstate'), and
toward 0 when the game ends. The step is spread over that board's patterns.
Every step is an addition, so weights live in ScyllaDB counters as integers
(weight * SCALE).
"""
from dataclasses import dataclass


@dataclass
class PolicyConfig:
    epsilon: float = 0.0          # TD learns fine greedily: tile spawns are random enough
    alpha: float = 0.1            # TD step size, before dividing by the number of patterns
    scale: int = 1000             # weights are stored as round(weight * scale)


@dataclass
class Option:
    move: str
    gain: int
    value: float = 0.0
    coverage: float = 0.0         # fraction of this afterstate's patterns found in memory (shown live)

    @property
    def total(self):
        return self.gain + self.value


def value(features, weights, scale):
    """V(board) = sum of its patterns' weights (missing patterns weigh 0)."""
    return sum(weights.get(f, 0) for f in features) / scale


def coverage(features, weights):
    return sum(1 for f in features if f in weights) / len(features)


def choose(options, rng, cfg):
    """Return (move, path)."""
    if cfg.epsilon and rng.random() < cfg.epsilon:
        return rng.choice(options).move, "explore"
    return max(options, key=lambda o: o.total).move, "memory"


def td_increments(features, old_value, target, n_features, cfg):
    """Counter increments that move V(features) toward target.

    One step of alpha/n * (target - old) per pattern occurrence; a pattern that
    occurs k times on the board (symmetric boards) gets k steps, matching how it
    counts k times in V.
    """
    step = round(cfg.alpha / n_features * (target - old_value) * cfg.scale)
    if not step:
        return {}
    inc = {}
    for f in features:
        inc[f] = inc.get(f, 0) + step
    return inc

