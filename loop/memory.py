"""ScyllaDB-backed shared memory of afterstate outcomes.

One partition per canonical afterstate key (the board right after a move, before
the random tile): how often it was reached and the points scored after it.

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


def _schema(rf, tablets_clause):
    return [
        f"CREATE KEYSPACE IF NOT EXISTS {KEYSPACE} WITH replication = "
        f"{{'class': 'NetworkTopologyStrategy', 'replication_factor': {rf}}}{tablets_clause}",
        f"CREATE TABLE IF NOT EXISTS {KEYSPACE}.afterstates ("
        "board text PRIMARY KEY, plays counter, future_score counter)",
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


class Memory:
    lost_callbacks = 0

    def __init__(self, on_read=None, on_write=None):
        """on_read/on_write(seconds, ok) are latency callbacks for metrics."""
        self.on_read = on_read or (lambda s, ok: None)
        self.on_write = on_write or (lambda s, ok: None)
        self.write_errors = 0
        self._write_sem = asyncio.Semaphore(int(os.environ.get("WRITE_CONCURRENCY", "128")))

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
        self._ensure_schema()
        self.session.set_keyspace(KEYSPACE)
        self.q_read = self.session.prepare("SELECT plays, future_score FROM afterstates WHERE board = ?")
        self.q_write = self.session.prepare(
            "UPDATE afterstates SET plays = plays + 1, future_score = future_score + ? WHERE board = ?")
        self.q_write.is_idempotent = False

    def _ensure_schema(self):
        rf = int(os.environ.get("SCYLLA_RF", "1"))
        try:
            stmts = _schema(rf, " AND tablets = {'enabled': false}")
            self.session.execute(stmts[0])
        except Exception as e:  # older ScyllaDB without tablets syntax
            log.info("keyspace without tablets clause (%s)", e)
            stmts = _schema(rf, "")
            self.session.execute(stmts[0])
        self.session.execute(stmts[1])

    async def read(self, key):
        """Return (plays, future_score_sum) for one afterstate key, (0, 0) if unseen."""
        try:
            rows = await _aio(self.session.execute_async(self.q_read, (key,)), self.on_read)
        except TimeoutError:
            self.on_read(SAFETY_TIMEOUT, False)
            raise
        row = rows[0] if rows else None
        return (row.plays or 0, row.future_score or 0) if row else (0, 0)

    async def read_many(self, keys):
        """{key: (plays, future_score_sum)} for a turn's afterstates: concurrent
        single-partition reads (token-aware), not a multi-partition IN."""
        keys = list(dict.fromkeys(keys))
        res = await asyncio.gather(*(self.read(k) for k in keys), return_exceptions=True)
        return {k: (r if not isinstance(r, BaseException) else (0, 0)) for k, r in zip(keys, res)}

    async def record(self, key, future_score):
        """plays += 1, future_score += future_score. Dropped (not retried) on failure."""
        async with self._write_sem:
            try:
                await _aio(self.session.execute_async(self.q_write, (future_score, key)),
                           self.on_write)
            except Exception as e:
                if isinstance(e, TimeoutError):
                    self.on_write(SAFETY_TIMEOUT, False)
                self.write_errors += 1
                if self.write_errors % 1000 == 1:
                    log.warning("dropped counter write(s) (%d so far): %s", self.write_errors, e)

    async def record_game(self, trajectory, final_score):
        """trajectory: [(afterstate_key, score_after_move)]. Concurrent individual updates,
        bounded by WRITE_CONCURRENCY: consecutive turns are almost always different
        partitions, so partition-grouped batches would hold ~one row each, and
        cross-partition batches are an anti-pattern."""
        await asyncio.gather(*(self.record(k, final_score - after) for k, after in trajectory))

    def reset(self):
        self.session.execute("TRUNCATE afterstates", timeout=120)

    def close(self):
        self.cluster.shutdown()
