"""Truncate the memory tables (g2048.ntuple and g2048.positions) for a fresh demo run:
`python -m scripts.reset` (same env vars as the runner)."""
from loop.memory import Memory

if __name__ == "__main__":
    m = Memory()
    m.connect()
    m.reset()
    m.close()
    print("g2048.ntuple and g2048.positions truncated")
