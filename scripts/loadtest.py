"""Step the runner's concurrency and report throughput/latency per step (milestone 5).

    python -m scripts.loadtest 100,200,400,800,1600 60
"""
import asyncio
import json
import sys

import aiohttp


async def main(levels, secs, url="http://localhost:8048/ws"):
    async with aiohttp.ClientSession() as s, s.ws_connect(url, heartbeat=20) as ws:
        print(f"{'games':>6} {'dec/s':>8} {'hit%':>6} {'srv r p50':>9} {'srv r p99':>9} {'srv w p99':>9} "
              f"{'cli r p50':>9} {'cli r p99':>9} {'cli w p99':>9} {'busy':>5}", flush=True)
        for n in levels:
            await ws.send_str(json.dumps({"op": "concurrency", "value": n}))
            pts, t_end = [], None
            async for msg in ws:
                m = json.loads(msg.data)
                if m["type"] != "tick":
                    continue
                p = m["point"]
                t_end = t_end or p["t"] + secs
                if p["t"] > t_end - secs + 15:  # skip 15 s of ramp
                    pts.append((p, m["status"]))
                if p["t"] >= t_end:
                    break
            avg = lambda k: sum((p.get(k) or 0) for p, _ in pts) / len(pts)
            dps = sum(sum(p["dps"].values()) for p, _ in pts) / len(pts)
            busy = min(st.get("workers_busy", 0) for _, st in pts)
            print(f"{n:6d} {dps:8.0f} {100 * avg('hit'):6.1f} {avg('srv_read_p50'):9.2f} {avg('srv_read_p99'):9.2f} "
                  f"{avg('srv_write_p99'):9.2f} {avg('read_p50'):9.2f} {avg('read_p99'):9.2f} "
                  f"{avg('write_p99'):9.2f} {busy:5d}", flush=True)


if __name__ == "__main__":
    asyncio.run(main([int(x) for x in sys.argv[1].split(",")], float(sys.argv[2])))
