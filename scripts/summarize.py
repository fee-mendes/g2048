"""Summarize a JSONL recording from scripts/record.py: python -m scripts.summarize run.jsonl [step_seconds]"""
import json
import sys


def main(path, step=60):
    pts = [json.loads(line) for line in open(path)]
    print(f"{'t(min)':>6} {'dec/s':>8} {'hit%':>6} {'games':>7} {'avg':>6} {'laya/s':>7} "
          f"{'srv r p99':>9} {'srv w p99':>9} {'cli r p99':>9} {'reads/s':>8} {'writes/s':>8}")
    last = None
    for p in pts:
        if last is not None and p["t"] - last < step and p is not pts[-1]:
            continue
        last = p["t"]
        win = [q for q in pts if p["t"] - 10 < q["t"] <= p["t"]]  # 10 s average
        avg = lambda k: sum(q[k] or 0 for q in win) / len(win)
        dps = sum(sum(q["dps"].values()) for q in win) / len(win)
        hits = [q["hit"] for q in win if q["hit"] is not None]
        print(f"{p['t'] / 60:6.1f} {dps:8.0f} {100 * sum(hits) / max(len(hits), 1):6.1f} "
              f"{p['summary']['totals']['games']:7d} {p['avg_score'] or 0:6.0f} {avg('laya_states_s'):7.0f} "
              f"{p.get('srv_read_p99') or 0:9.2f} {p.get('srv_write_p99') or 0:9.2f} {p['read_p99'] or 0:9.2f} "
              f"{avg('reads_s'):8.0f} {avg('writes_s'):8.0f}")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 60)
