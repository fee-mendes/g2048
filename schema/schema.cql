-- Applied automatically by the runner at startup (loop/memory.py), with the
-- replication factor taken from SCYLLA_RF (default 1; use 3 on ScyllaDB Cloud).
-- Counter tables require vnodes on ScyllaDB versions without counter-on-tablets
-- support, hence `tablets = {'enabled': false}`.

CREATE KEYSPACE IF NOT EXISTS g2048
  WITH replication = {'class': 'NetworkTopologyStrategy', 'replication_factor': 1}
  AND tablets = {'enabled': false};

-- One partition per canonical afterstate: the board right after a move, before
-- the random tile spawns. Each turn reads the afterstate of every legal move.
CREATE TABLE IF NOT EXISTS g2048.afterstates (
  board        text PRIMARY KEY,  -- canonical afterstate key (see engine/canonical.py)
  plays        counter,           -- how many times a game reached this afterstate
  future_score counter            -- sum of points scored after reaching it, to game end
);
