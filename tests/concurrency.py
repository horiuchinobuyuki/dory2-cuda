"""Closed-loop 4096+256 SSE benchmark. Start a dedicated local K=2 server first."""

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def prompt(i):
    rng = random.Random(77777 + i)
    colors = [
        "red",
        "green",
        "blue",
        "orange",
        "black",
        "brown",
        "yellow",
        "white",
        "gray",
        "silver",
    ]
    return "".join(" " + rng.choice(colors) for _ in range(4096))


def run(engine, port, c, base, count, loop_mode=None):
    url = f"http://127.0.0.1:{port}/v1/completions"
    barrier = threading.Barrier(c, timeout=60)

    def client(slot):
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        work = []
        for j in range(count):
            i = base + j * c + slot
            body = {
                "prompt": prompt(i),
                "max_tokens": 256,
                "model": "dory",
                "ignore_eos": True,
                "seed": 42,
                "temperature": 0.0,
                "top_p": 1.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if engine == "llama":
                body.update(cache_prompt=False, repeat_penalty=1.0)
            elif engine == "vllm":
                body.update(add_special_tokens=False)
                if loop_mode:
                    body["vllm_xargs"] = {
                        "num_loops": 1 + i % 4 if loop_mode == "mixed" else 2
                    }
            else:
                body.update(
                    num_loops=1 + i % 4 if loop_mode == "mixed" else 2,
                    enable_thinking=False,
                    return_token_ids=True,
                )
            req = urllib.request.Request(
                url, json.dumps(body).encode(), {"Content-Type": "application/json"}
            )
            work.append((i, req))
        barrier.wait()
        result = []
        for i, req in work:
            first = last = reason = usage = None
            chunks = []
            token_ids = []
            start = time.monotonic()
            with http.open(req, timeout=1200) as res:
                for line in res:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    obj = json.loads(data)
                    usage = obj.get("usage") or usage
                    for choice in obj["choices"]:
                        token_ids.extend(choice.get("token_ids", []))
                        text = choice.get("text")
                        if text:
                            last = time.monotonic()
                            first = first or last
                            chunks.append(text)
                        reason = choice.get("finish_reason") or reason
            end = time.monotonic()
            if (
                not usage
                or (usage["prompt_tokens"], usage["completion_tokens"], reason)
                != (4096, 256, "length")
                or not first
                or last <= first
            ):
                raise RuntimeError((i, usage, reason))
            if engine == "d2c":
                assert len(token_ids) == 256
            answer = "".join(chunks)
            result.append(
                {
                    "id": i,
                    "slot": slot,
                    "k": 1 + i % 4 if loop_mode == "mixed" else 2,
                    "start": start,
                    "first": first,
                    "last": last,
                    "end": end,
                    "ttft_ms": 1000 * (first - start),
                    "tpot_ms": 1000 * (last - first) / 255,
                    "input": 4096,
                    "output": 256,
                    "finish": reason,
                    "chunks": len(chunks),
                    "cached": (usage.get("prompt_tokens_details") or {}).get(
                        "cached_tokens"
                    ),
                    "sha256": hashlib.sha256(answer.encode()).hexdigest(),
                    **(
                        {
                            "token_sha256": hashlib.sha256(
                                json.dumps(token_ids).encode()
                            ).hexdigest()
                        }
                        if token_ids
                        else {}
                    ),
                    "replacement": "\ufffd" in answer,
                }
            )
        return result

    with ThreadPoolExecutor(c) as pool:
        rows = [r for group in pool.map(client, range(c)) for r in group]
    origin = min(r["start"] for r in rows)
    for r in rows:
        for k in ("start", "first", "last", "end"):
            r[k] -= origin
    wall = max(r["end"] for r in rows)
    span = max(r["last"] for r in rows) - min(r["first"] for r in rows)
    result = {
        "engine": engine,
        "concurrency": c,
        "requests": len(rows),
        "wall_s": wall,
        "output_tok_s": 256 * len(rows) / wall,
        "decode_span_tok_s": 255 * len(rows) / span,
        "rows": rows,
    }
    for k in ("ttft_ms", "tpot_ms"):
        x = sorted(r[k] for r in rows)
        result[k] = [statistics.median(x), x[math.ceil(0.95 * len(x)) - 1]]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["vllm", "llama", "d2c"])
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    args = p.parse_args()
    run(args.engine, args.port, 1, 9999, 1)
    for c in args.levels:
        row = run(args.engine, args.port, c, c * 100, max(2, 8 // c))
        print(json.dumps(row), flush=True)
        print(
            c,
            round(row["output_tok_s"], 2),
            row["ttft_ms"],
            row["tpot_ms"],
            file=sys.stderr,
            flush=True,
        )
