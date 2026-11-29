import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx


def load_requests(path):
    requests = []
    with path.open(encoding="utf-8") as source:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "input_ids" in row:
                payload = {"input_ids": row["input_ids"]}
            else:
                payload = {"text": row["prompt"]}
            requests.append((row.get("id", index), payload))
    if not requests:
        raise ValueError("The input file contains no requests")
    return requests


async def benchmark(args):
    requests = load_requests(args.input)
    limit = asyncio.Semaphore(args.concurrency)
    sampling = {
        "temperature": 0,
        "max_new_tokens": args.max_new_tokens,
        "ignore_eos": args.fixed_tokens,
    }
    async with httpx.AsyncClient(
        base_url=args.url, timeout=args.timeout, trust_env=False
    ) as client:

        async def generate(request):
            request_id, payload = request
            async with limit:
                begin = time.perf_counter()
                response = await client.post(
                    "/generate", json={**payload, "sampling_params": sampling}
                )
                response.raise_for_status()
                result = response.json()
                latency = time.perf_counter() - begin
            meta = result["meta_info"]
            if meta["finish_reason"]["type"] == "abort":
                raise RuntimeError(meta["finish_reason"])
            return {
                "id": request_id,
                "prompt_tokens": meta["prompt_tokens"],
                "output_tokens": meta["completion_tokens"],
                "output_ids": result["output_ids"],
                "latency_s": latency,
                "text": result["text"],
            }

        if args.warmup:
            await generate(requests[0])
        begin = time.perf_counter()
        rows = await asyncio.gather(*(generate(request) for request in requests))
        elapsed = time.perf_counter() - begin
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    count = sum(row["output_tokens"] for row in rows)
    print(
        json.dumps(
            {
                "requests": len(rows),
                "output_tokens": count,
                "elapsed_s": elapsed,
                "output_tokens_per_s": count / elapsed,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--concurrency", default=1, type=int)
    parser.add_argument("--max-new-tokens", default=32, type=int)
    parser.add_argument("--timeout", default=1800.0, type=float)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--fixed-tokens", action="store_true")
    args = parser.parse_args()
    if min(args.concurrency, args.max_new_tokens, args.timeout) <= 0:
        parser.error("concurrency, max-new-tokens and timeout must be positive")
    asyncio.run(benchmark(args))


if __name__ == "__main__":
    main()
