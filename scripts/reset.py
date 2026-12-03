"""Truncate the n-tuple memory (g2048.ntuple) for a fresh demo run:
`python -m scripts.reset` (same env vars as the runner)."""
from loop.memory import Memory

if __name__ == "__main__":
    m = Memory()
    m.connect()
    m.reset()
    m.close()
    print("g2048.ntuple truncated")
