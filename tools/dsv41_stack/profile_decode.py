# SPDX-License-Identifier: Apache-2.0
"""Drive an exact per-rank Decode batch and profile only the full window."""

import argparse
import asyncio
import json
import random
import re
import time
from pathlib import Path

import aiohttp

RUNNING = re.compile(r"^vllm:num_requests_running(?:\{[^}]*\})? ([\d.]+)", re.M)


async def running(session, endpoint):
    async with session.get(f"{endpoint}/metrics") as response:
        response.raise_for_status()
        samples = RUNNING.findall(await response.text())
        if not samples:
            raise RuntimeError(f"Missing running-request metric at {endpoint}")
        return int(sum(float(value) for value in samples))


async def post_profile(session, endpoint, action):
    async with session.post(f"{endpoint}/{action}_profile") as response:
        if response.status != 200:
            raise RuntimeError(f"{action}_profile returned {response.status}: {await response.text()}")


def request_body(shared_tokens, rank, index, output_tokens, salt, prompt_len):
    tail_rng = random.Random((rank + 1) * 1_000_000 + index)
    tail = ",".join(str(tail_rng.randrange(1000, 80999)) for _ in range(prompt_len - 126976))
    header = json.dumps(
        {
            "model": "dsv4_1",
            "max_tokens": output_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": False,
            "cache_salt": salt,
        },
        separators=(",", ":"),
    ).encode()
    return header[:-1] + b',"prompt":[' + shared_tokens + b"," + tail.encode() + b"]}"


async def completion(session, endpoint, shared_tokens, rank, index, output, salt, prompt_len):
    body = request_body(shared_tokens, rank, index, output, salt, prompt_len)
    async with session.post(
        f"{endpoint}/v1/completions", data=body, headers={"Content-Type": "application/json"}
    ) as response:
        if response.status != 200:
            raise RuntimeError(f"rank {rank} request {index}: HTTP {response.status} {(await response.text())[:600]}")
        usage = (await response.json())["usage"]
        if usage["prompt_tokens"] != prompt_len or usage["completion_tokens"] != output:
            raise RuntimeError(f"rank {rank} request {index}: unexpected usage {usage}")
        return usage


async def main(args):
    endpoints = [f"http://{host}:{19400 + local_rank}" for host in args.hosts for local_rank in range(args.ranks_per_host)]
    if len(endpoints) != 16:
        raise ValueError("Provide sixteen ranks in total")
    rng = random.Random(64128)
    shared = ",".join(str(rng.randrange(1000, 80999)) for _ in range(126976)).encode()
    connector = aiohttp.TCPConnector(limit=0, limit_per_host=args.bs + 8)
    timeout = aiohttp.ClientTimeout(total=900, sock_connect=15)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        await asyncio.gather(*(
            completion(session, ep, shared, rank, -1, 1, args.salt, 126977)
            for rank, ep in enumerate(endpoints)
        ))
        tasks = [
            asyncio.create_task(completion(session, ep, shared, rank, index, 1024, args.salt, 131072))
            for rank, ep in enumerate(endpoints)
            for index in range(args.bs)
        ]
        capture = False
        samples = []
        start = time.monotonic()
        try:
            while time.monotonic() - start < 240:
                if any(task.done() for task in tasks):
                    raise RuntimeError("At least one completion ended before the full batch was confirmed")
                counts = await asyncio.gather(*(running(session, ep) for ep in endpoints))
                samples.append({"ts": time.time(), "running": counts})
                if all(count == args.bs for count in counts):
                    await post_profile(session, endpoints[0], "start")
                    capture = True
                    await asyncio.sleep(args.seconds)
                    counts = await asyncio.gather(*(running(session, ep) for ep in endpoints))
                    samples.append({"ts": time.time(), "running": counts})
                    if any(count != args.bs for count in counts):
                        raise RuntimeError(f"Rank load drifted inside the profiling window: {counts}")
                    break
                await asyncio.sleep(0.15)
            if not capture:
                raise RuntimeError("No all-rank full-batch window")
            await post_profile(session, endpoints[0], "stop")
            capture = False
            results = await asyncio.gather(*tasks)
            print(f"BS{args.bs} complete, {len(results)} successful requests", flush=True)
        finally:
            args.evidence.write_text(json.dumps(samples, indent=2))
            if capture:
                await post_profile(session, endpoints[0], "stop")
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hosts", nargs="+", required=True)
    parser.add_argument("--ranks-per-host", type=int, choices=(8, 16), default=8)
    parser.add_argument("--bs", type=int, choices=(8, 64), required=True)
    parser.add_argument("--salt", required=True)
    parser.add_argument("--seconds", type=float, default=1.5)
    parser.add_argument("--evidence", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
