"""Record the runner's per-second dashboard points to a JSONL file (for the README numbers).

    python -m scripts.record run.jsonl
"""
import asyncio
import json
import sys

import aiohttp


async def main(path, url="http://localhost:8048/ws"):
    async with aiohttp.ClientSession() as s, s.ws_connect(url, heartbeat=20) as ws:
        with open(path, "a") as f:
            async for msg in ws:
                m = json.loads(msg.data)
                if m["type"] == "tick":
                    f.write(json.dumps({**m["point"], "summary": m["summary"]}) + "\n")
                    f.flush()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
