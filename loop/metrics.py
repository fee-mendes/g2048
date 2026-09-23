"""Metrics shared by the game workers and the main process.

Workers keep cheap local counters and log-bucket latency histograms
(`WorkerStats`) and hand them over once per second. The main process merges
them (`Aggregator`) into one dashboard point per second and exposes cumulative
Prometheus metrics for Grafana through a custom collector.
"""
import math
import time
from collections import Counter, deque

from prometheus_client.core import (CounterMetricFamily, GaugeMetricFamily,
                                    HistogramMetricFamily)

PATHS = ("memory", "explore", "laya", "fallback")

# Log-spaced latency buckets from 10us to ~10s (20% apart); mergeable across processes.
_LAT_MIN, _LAT_GROWTH, _LAT_N = 10e-6, 1.2, 80
_LAT_LOG = math.log(_LAT_GROWTH)
LAT_BOUNDS = [_LAT_MIN * _LAT_GROWTH ** i for i in range(_LAT_N)]
PROM_LAT_BUCKETS = (.0002, .0005, .001, .002, .003, .005, .0075, .01, .015, .025, .05, .1, .25, .5, 1, 2.5)
SCORE_BUCKETS = (250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 32000, 64000)
TILE_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


def lat_index(seconds):
    if seconds <= _LAT_MIN:
        return 0
    return min(_LAT_N - 1, int(math.log(seconds / _LAT_MIN) / _LAT_LOG) + 1)


def lat_percentile(counts, q):
    """Upper bound of the bucket holding quantile q, in seconds (None if empty)."""
    total = sum(counts)
    if not total:
        return None
    target, acc = q * total, 0
    for i, c in enumerate(counts):
        acc += c
        if acc >= target:
            return LAT_BOUNDS[i]
    return LAT_BOUNDS[-1]


class WorkerStats:
    """Per-worker counters since the last flush. Hot path: plain ints and lists."""

    def __init__(self):
        self._new()

    def _new(self):
        self.dec = Counter()
        self.reads = [0] * _LAT_N
        self.writes = [0] * _LAT_N
        self.read_errors = self.write_errors = 0
        self.games = []                  # (score, max_tile)
        self.turn_hits = Counter()
        self.turn_total = Counter()

    def decision(self, path, turn):
        self.dec[path] += 1
        b = min(turn // 50, 12)
        self.turn_total[b] += 1
        if path == "memory" or path == "explore":
            self.turn_hits[b] += 1

    def read(self, seconds, ok):
        self.reads[lat_index(seconds)] += 1
        if not ok:
            self.read_errors += 1

    def write(self, seconds, ok):
        self.writes[lat_index(seconds)] += 1
        if not ok:
            self.write_errors += 1

    def game_done(self, score, max_tile):
        self.games.append((score, max_tile))

    def flush(self):
        out = {"dec": dict(self.dec), "reads": self.reads, "writes": self.writes,
               "read_errors": self.read_errors, "write_errors": self.write_errors,
               "games": self.games, "turn_hits": dict(self.turn_hits),
               "turn_total": dict(self.turn_total)}
        self._new()
        return out


class Aggregator:
    """Main-process view: merges worker flushes, keeps history and Prometheus totals."""

    def __init__(self, history_seconds=7200, score_window=500):
        self.history = deque(maxlen=history_seconds)
        self.score_window = score_window
        self.reset()

    def reset(self):
        self.history.clear()
        self.t0 = self.last_tick = time.time()
        self.recent_scores = deque(maxlen=self.score_window)
        self.recent_tiles = deque(maxlen=1000)
        self.turn_hits, self.turn_total = Counter(), Counter()
        self.best_score = self.best_tile = 0
        self._laya = [0, 0, []]          # states, calls, latencies since last tick
        self.server = {}                 # latest server-side latency from ScyllaDB
        # Cumulative, for Prometheus (never reset: Prometheus counters must be monotonic).
        if not hasattr(self, "cum"):
            self.cum = {"dec": Counter(), "reads": [0] * _LAT_N, "writes": [0] * _LAT_N,
                        "errors": Counter(), "games": 0, "score_sum": 0,
                        "score_b": [0] * len(SCORE_BUCKETS), "tile_b": [0] * len(TILE_BUCKETS),
                        "laya_states": 0, "laya_calls": 0}

    def laya_batch(self, n, seconds):
        self._laya[0] += n
        self._laya[1] += 1
        self._laya[2].append(seconds)
        self.cum["laya_states"] += n
        self.cum["laya_calls"] += 1

    def tick(self, flushes, extra):
        now = time.time()
        dt = max(now - self.last_tick, 1e-6)
        self.last_tick = now
        dec, reads, writes, games = Counter(), [0] * _LAT_N, [0] * _LAT_N, []
        for f in flushes:
            dec.update(f["dec"])
            for i, c in enumerate(f["reads"]):
                reads[i] += c
            for i, c in enumerate(f["writes"]):
                writes[i] += c
            games += f["games"]
            self.cum["errors"]["read"] += f["read_errors"]
            self.cum["errors"]["write"] += f["write_errors"]
            for k, v in f["turn_hits"].items():
                self.turn_hits[int(k)] += v
            for k, v in f["turn_total"].items():
                self.turn_total[int(k)] += v
        self._cumulate(dec, reads, writes, games)
        for score, tile in games:
            self.recent_scores.append(score)
            self.recent_tiles.append(tile)
            self.best_score = max(self.best_score, score)
            self.best_tile = max(self.best_tile, tile)
        n = sum(dec.values())
        lat = sorted(self._laya[2])
        point = {
            "t": round(now - self.t0, 1),
            "dps": {p: round(dec[p] / dt, 1) for p in PATHS},
            "hit": (dec["memory"] + dec["explore"]) / n if n else None,
            "games_s": round(len(games) / dt, 2),
            "avg_score": round(sum(self.recent_scores) / len(self.recent_scores))
            if self.recent_scores else None,
            "read_p50": _ms(lat_percentile(reads, .5)), "read_p99": _ms(lat_percentile(reads, .99)),
            "write_p50": _ms(lat_percentile(writes, .5)), "write_p99": _ms(lat_percentile(writes, .99)),
            "reads_s": round(sum(reads) / dt), "writes_s": round(sum(writes) / dt),
            "laya_states_s": round(self._laya[0] / dt, 1),
            "laya_batch_ms": _ms(lat[len(lat) // 2]) if lat else None,
            "laya_avg_batch": round(self._laya[0] / self._laya[1], 1) if self._laya[1] else None,
            **self.server,
            **extra,
        }
        self._laya = [0, 0, []]
        self.history.append(point)
        return point

    def _cumulate(self, dec, reads, writes, games):
        c = self.cum
        c["dec"].update(dec)
        for i in range(_LAT_N):
            c["reads"][i] += reads[i]
            c["writes"][i] += writes[i]
        for score, tile in games:
            c["games"] += 1
            c["score_sum"] += score
            for i, b in enumerate(SCORE_BUCKETS):
                if score <= b:
                    c["score_b"][i] += 1
            for i, b in enumerate(TILE_BUCKETS):
                if tile <= b:
                    c["tile_b"][i] += 1

    def decay_turn_hits(self):
        for c in (self.turn_hits, self.turn_total):
            for k in c:
                c[k] //= 2

    def summary(self):
        tiles = Counter(self.recent_tiles)
        return {
            "totals": {"games": self.cum["games"], **{p: self.cum["dec"][p] for p in PATHS}},
            "best_score": self.best_score,
            "best_tile": self.best_tile,
            "max_tiles": {str(k): v for k, v in sorted(tiles.items())},
            "hit_by_turn": [
                {"turn": b * 50, "hit": self.turn_hits[b] / self.turn_total[b], "n": self.turn_total[b]}
                for b in sorted(self.turn_total) if self.turn_total[b]],
        }


class PromCollector:
    """Exposes the aggregator's cumulative totals in Prometheus format."""

    def __init__(self, agg, active_games):
        self.agg = agg
        self.active_games = active_games

    def collect(self):
        c = self.agg.cum
        m = CounterMetricFamily("decisions", "Decisions by path", labels=["path"])
        for p in PATHS:
            m.add_metric([p], c["dec"][p])
        yield m
        yield _lat_hist("scylla_read_latency_seconds", "Client-side read latency", c["reads"])
        yield _lat_hist("scylla_write_latency_seconds", "Client-side counter write latency", c["writes"])
        m = CounterMetricFamily("scylla_errors", "Failed requests (writes dropped, not retried)",
                                labels=["op"])
        for op in ("read", "write"):
            m.add_metric([op], c["errors"][op])
        yield m
        yield CounterMetricFamily("games_completed", "Finished games", value=c["games"])
        yield _hist("game_final_score", "Final score per game", SCORE_BUCKETS, c["score_b"],
                    c["games"], c["score_sum"])
        yield _hist("game_max_tile", "Largest tile per game", TILE_BUCKETS, c["tile_b"], c["games"], 0)
        yield GaugeMetricFamily("active_games", "Games in progress", value=self.active_games())
        yield CounterMetricFamily("laya_states", "States sent to Laya", value=c["laya_states"])
        yield CounterMetricFamily("laya_calls", "Laya model calls", value=c["laya_calls"])


def _hist(name, doc, bounds, cum_counts, count, total):
    buckets = [(str(b), cum_counts[i]) for i, b in enumerate(bounds)] + [("+Inf", count)]
    return HistogramMetricFamily(name, doc, buckets=buckets, sum_value=total)


def _lat_hist(name, doc, counts):
    buckets, acc, i = [], 0, 0
    total = sum(counts)
    approx_sum = sum(c * LAT_BOUNDS[j] for j, c in enumerate(counts))
    for b in PROM_LAT_BUCKETS:
        while i < _LAT_N and LAT_BOUNDS[i] <= b * 1.0000001:
            acc += counts[i]
            i += 1
        buckets.append((str(b), acc))
    buckets.append(("+Inf", total))
    return HistogramMetricFamily(name, doc, buckets=buckets, sum_value=approx_sum)


def _ms(s):
    return None if s is None else round(s * 1000, 3)
