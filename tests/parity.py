"""Compare 16 greedy outputs in isolation and under continuous batching at C=8."""

import argparse
import json

from concurrency import run

p = argparse.ArgumentParser()
p.add_argument("engine", choices=["vllm", "llama", "d2c"])
p.add_argument("--port", type=int, default=8080)
p.add_argument("--mixed", action="store_true")
args = p.parse_args()
mode = "mixed" if args.mixed else "fixed"
if args.mixed and args.engine != "d2c":
    p.error("Use mixed.py for vLLM")
groups = [
    run(args.engine, args.port, 1, 31000 + i, 1, mode if args.mixed else None)
    for i in range(16)
]
parallel = run(args.engine, args.port, 8, 31000, 2, mode if args.mixed else None)
key = "token_sha256" if args.engine == "d2c" else "sha256"
refs = {x["rows"][0]["id"]: x["rows"][0][key] for x in groups}
matches = sum(row[key] == refs[row["id"]] for row in parallel["rows"])
print(
    json.dumps(
        {"mode": mode, "isolated": groups, "parallel": parallel, "matches": matches}
    )
)
