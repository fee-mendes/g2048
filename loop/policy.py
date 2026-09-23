"""Move selection from memory. Pure functions: no I/O, easy to test and reuse.

The memory stores the value of *afterstates*: the board right after a move and
before the random tile spawns. An afterstate is a deterministic consequence of
the move, so "how good is the board I'd land on" is a much sharper question than
"how good is pressing Down from roughly this board", and it learns far faster
(scripts/sim_afterstate.py: ~4.5k avg score and 44% of games reaching 512 after
10k games, vs ~1.6k and 1% for per-(board, move) memory).

Per turn, each legal move m is an option (m, gain, plays, future_sum):
gain = points the move scores now; plays/future_sum = memory for its afterstate.

  no afterstate seen yet  -> ask the decider (Laya)                      path=laya
  else, one draw r:
    r < EPSILON           -> least-played option (random tie-break)      path=explore
    otherwise             -> UCB1 on gain + mean future score            path=memory

Unseen afterstates get value 0 plus the largest exploration bonus, so they get
tried. Values are normalized by the best option's value so UCB_C is scale-free.
"""
import math
from dataclasses import dataclass


@dataclass
class PolicyConfig:
    epsilon: float = 0.05
    ucb_c: float = 0.1


@dataclass
class Option:
    move: str
    gain: int
    plays: int = 0
    future: int = 0

    @property
    def value(self):
        return self.gain + (self.future / self.plays if self.plays else 0.0)


def choose(options, rng, cfg):
    """Return (move, path). move is None when path == 'laya' (caller asks the decider)."""
    if not any(o.plays for o in options):
        return None, "laya"
    if rng.random() < cfg.epsilon:
        least = min(o.plays for o in options)
        return rng.choice([o for o in options if o.plays == least]).move, "explore"
    return ucb(options, cfg.ucb_c).move, "memory"


def ucb(options, c):
    top = max(abs(o.value) for o in options) or 1.0
    log_n = math.log(sum(o.plays for o in options) + 1)
    return max(options, key=lambda o: o.value / top + c * math.sqrt(log_n / (o.plays + 1)))


def best_legal(probabilities, legal):
    """Highest-probability legal option from a decider's per-option probabilities."""
    return max(legal, key=lambda m: probabilities.get(m, 0.0))
