-- Applied automatically by the runner at startup (loop/memory.py), with the
-- replication factor taken from SCYLLA_RF (default 1; use 3 on ScyllaDB Cloud).
-- Requires ScyllaDB 2026.3+ for counter tables on tablets (the default).

CREATE KEYSPACE IF NOT EXISTS g2048
  WITH replication = {'class': 'NetworkTopologyStrategy', 'replication_factor': 1};

-- N-tuple network weights: one single-row partition per (tuple, pattern).
-- A board's value is the sum of the weights of its ~32 patterns (engine/ntuple.py).
CREATE TABLE IF NOT EXISTS g2048.ntuple (
  tuple   tinyint,   -- which cell shape (0-3 for the default 4x4 set)
  pattern int,       -- the exact tile exponents in those cells, 4 bits per cell
  weight  counter,   -- round(weight * 1000); TD learning adds increments
  PRIMARY KEY ((tuple, pattern))
);
