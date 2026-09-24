"""ScyllaDB-backed shared memory: n-tuple pattern weights as counters.

One single-row partition per (tuple, pattern), holding round(weight * SCALE).
Every turn reads the weights of all patterns on the candidate boards; learning
adds increments. Increments are collected locally and flushed every FLUSH_MS as
one UPDATE per pattern carrying the *average* of that pattern's increments,
scaled down by an estimate of how many workers are pushing the same pattern
(see flush_steps). Summing them instead diverges: concurrent games read the
same stale weight and all push the same correction, multiplying the step size
by the number of games sharing a pattern. scripts/sim_ntuple_concurrent.py
reproduces all of this.

Prepared statements only, async execution bridged into asyncio. Counter
updates are not idempotent, so failed writes are logged and dropped, never
retried (a few lost increments are fine for this demo).
"""
import asyncio
import logging
import os
import time

from cassandra import ConsistencyLevel
from cassandra.auth import PlainTextAuthProvider
from cassandra.cluster import EXEC_PROFILE_DEFAULT, Cluster, ExecutionProfile
from cassandra.policies import (AddressTranslator, DCAwareRoundRobinPolicy,
                                FallthroughRetryPolicy, TokenAwarePolicy)

log = logging.getLogger("memory")

KEYSPACE = "g2048"


def _schema(rf):
    # ScyllaDB 2026.3+ supports counters on tablets, so the keyspace uses the default (tablets).
    return [
        f"CREATE KEYSPACE IF NOT EXISTS {KEYSPACE} WITH replication = "
        f"{{'class': 'NetworkTopologyStrategy', 'replication_factor': {rf}}}",
        f"CREATE TABLE IF NOT EXISTS {KEYSPACE}.ntuple ("
        "tuple tinyint, pattern int, weight counter, PRIMARY KEY ((tuple, pattern)))",
        # MEMORY=positions: whole boards (engine/positions.py), one row per move played from it.
        f"CREATE TABLE IF NOT EXISTS {KEYSPACE}.positions ("
        "board bigint, move tinyint, plays counter, score counter, PRIMARY KEY (board, move))",
    ]


class _ToContactPoint(AddressTranslator):
    """Single local node in Docker Desktop: the node advertises its container IP,
    which the host can't reach, so send everything to the contact point."""

    def __init__(self, host):
        self.host = host

    def translate(self, addr):
        return self.host


REQUEST_TIMEOUT = 5      # driver-side timeout
SAFETY_TIMEOUT = 15      # if the driver never calls back at all, fail the await anyway


def _aio(response_future, on_latency):
    """Wrap a driver ResponseFuture as an asyncio future.

    Latency is taken on the driver's I/O thread when the response arrives, so it
    measures the network + ScyllaDB, not how long a busy event loop took to resume
    the waiting coroutine. on_latency(seconds, ok) then runs on the event loop.
    A safety timer fails the future if the driver never calls back, so a lost
    callback can't park a game (or a write permit) forever.
    """
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    t0 = time.perf_counter()

    def ok(rows):
        dt = time.perf_counter() - t0
        loop.call_soon_threadsafe(_done, fut, on_latency, dt, rows, None, timer)

    def err(exc):
        dt = time.perf_counter() - t0
        loop.call_soon_threadsafe(_done, fut, on_latency, dt, None, exc, timer)

    timer = loop.call_later(SAFETY_TIMEOUT, _expire, fut)
    response_future.add_callbacks(ok, err)
    return fut


def _expire(fut):
    if not fut.done():
        Memory.lost_callbacks += 1
        fut.set_exception(TimeoutError("no response from driver in %ds" % SAFETY_TIMEOUT))


def _done(fut, on_latency, dt, rows, exc, timer):
    timer.cancel()
    if fut.done():  # already expired by the safety timer
        return
    on_latency(dt, exc is None)
    if exc is None:
        fut.set_result(rows)
    else:
        fut.set_exception(exc)


LEARN_CAP = int(os.environ.get("LEARN_CAP", "16"))


def flush_steps(batch, writers, cap=None):
    """One counter increment per pattern from {pattern: [sum of increments, count]}.

    The pattern's increments are averaged (concurrent games read the same stale weight
    and compute near-identical corrections; summing them diverged), divided by
    min(writers, count) (a pattern touched many times is likely being pushed by every
    worker), then counted min(count, cap) times: a fast worker makes many moves per
    flush, and a plain average collapsed them into one step. With 64 games at ~24
    moves per game per flush, plain averaging reached 7.5k average score after 3k
    simulated games vs 19.2k with a flush per move; cap 16 reached 18.5k.
    """
    cap = LEARN_CAP if cap is None else cap
    return {f: round(total / (n * min(writers, n)) * min(n, cap)) for f, (total, n) in batch.items()}


class Memory:
    lost_callbacks = 0

    def __init__(self, on_read=None, on_write=None, writers=1):
        """on_read/on_write(seconds, ok) are latency callbacks for metrics; writers is
        how many processes write increments concurrently (each one scales its steps down)."""
        self.writers = max(1, writers)
        self.on_read = on_read or (lambda s, ok: None)
        self.on_write = on_write or (lambda s, ok: None)
        self.write_errors = 0
        self.flush_interval = float(os.environ.get("FLUSH_MS", "100")) / 1000
        self._write_sem = asyncio.Semaphore(int(os.environ.get("WRITE_CONCURRENCY", "128")))
        self._pending = {}      # (tuple, pattern) -> [sum of increments, how many] not yet written

    def connect(self):
        hosts = os.environ.get("SCYLLA_HOSTS", "127.0.0.1").split(",")
        user, pw = os.environ.get("SCYLLA_USER"), os.environ.get("SCYLLA_PASSWORD")
        dc = os.environ.get("SCYLLA_DC")  # e.g. AWS_US_EAST_1 on ScyllaDB Cloud
        cl = getattr(ConsistencyLevel, os.environ.get("SCYLLA_CL", "LOCAL_ONE"))
        lb = TokenAwarePolicy(DCAwareRoundRobinPolicy(local_dc=dc) if dc else DCAwareRoundRobinPolicy())
        profile = ExecutionProfile(load_balancing_policy=lb, consistency_level=cl,
                                   retry_policy=FallthroughRetryPolicy(),
                                   request_timeout=REQUEST_TIMEOUT)
        kw = {}
        if len(hosts) == 1 and hosts[0] in ("127.0.0.1", "localhost"):
            kw["address_translator"] = _ToContactPoint(hosts[0])
        if user:
            kw["auth_provider"] = PlainTextAuthProvider(user, pw)
        self.cluster = Cluster(hosts, execution_profiles={EXEC_PROFILE_DEFAULT: profile},
                               protocol_version=4, **kw)
        self.session = self.cluster.connect()
        for stmt in _schema(int(os.environ.get("SCYLLA_RF", "1"))):
            self.session.execute(stmt)
        self.session.set_keyspace(KEYSPACE)
        self.q_read = self.session.prepare("SELECT weight FROM ntuple WHERE tuple = ? AND pattern = ?")
        self.q_write = self.session.prepare(
            "UPDATE ntuple SET weight = weight + ? WHERE tuple = ? AND pattern = ?")
        self.q_write.is_idempotent = False

    async def read(self, feature):
        """Stored weight of one (tuple, pattern), or None if the row doesn't exist."""
        try:
            rows = await _aio(self.session.execute_async(self.q_read, feature), self.on_read)
        except TimeoutError:
            self.on_read(SAFETY_TIMEOUT, False)
            raise
        return rows[0].weight if rows else None

    async def read_weights(self, features):
        """{feature: weight} for the rows that exist, among a turn's distinct features.
        Concurrent single-partition reads (token-aware); a failed read counts as missing."""
        feats = list(features)
        res = await asyncio.gather(*(self.read(f) for f in feats), return_exceptions=True)
        return {f: w for f, w in zip(feats, res) if w is not None and not isinstance(w, BaseException)}

    def add(self, increments):
        """Queue counter increments {feature: int} for the next flush."""
        p = self._pending
        for f, d in increments.items():
            e = p.get(f)
            if e is None:
                p[f] = [d, 1]
            else:
                e[0] += d
                e[1] += 1

    async def flusher(self):
        """Every FLUSH_MS, write one averaged increment per pattern touched since the last flush."""
        while True:
            await asyncio.sleep(self.flush_interval)
            batch, self._pending = self._pending, {}
            writes = [self._write(f, d) for f, d in flush_steps(batch, self.writers).items() if d]
            if writes:
                await asyncio.gather(*writes)

    async def _write(self, feature, delta):
        async with self._write_sem:
            try:
                await _aio(self.session.execute_async(self.q_write, (delta, *feature)), self.on_write)
            except Exception as e:
                if isinstance(e, TimeoutError):
                    self.on_write(SAFETY_TIMEOUT, False)
                self.write_errors += 1
                if self.write_errors % 1000 == 1:
                    log.warning("dropped counter write(s) (%d so far): %s", self.write_errors, e)

    def drop_pending(self):
        self._pending = {}

    def reset(self):
        self.session.execute("TRUNCATE ntuple", timeout=120)
        self.session.execute("TRUNCATE positions", timeout=120)

    def close(self):
        self.cluster.shutdown()
