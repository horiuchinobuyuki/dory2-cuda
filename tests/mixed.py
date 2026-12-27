"""Check vLLM Dory2 per-request K against isolated greedy generation."""

import argparse
import json
import urllib.error
import urllib.request

from concurrency import run

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=8080)
args = p.parse_args()
url = f"http://127.0.0.1:{args.port}/v1/completions"
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def probe(k):
    body = {
        "model": "dory",
        "prompt": " What is the capital of Spain?",
        "temperature": 0.0,
        "max_tokens": 1,
        "vllm_xargs": {"num_loops": k},
    }
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with http.open(req, timeout=120) as f:
        return json.load(f)


probe(2)
try:
    probe(5)
except urllib.error.HTTPError as e:
    err = e.read().decode(errors="replace")
    if e.code != 400 or "num_loops" not in err:
        raise
else:
    raise RuntimeError("Unsupported admission validation for per-request K")


def compare(mode):
    groups = [run("vllm", args.port, 1, 31000 + i, 1, mode) for i in range(16)]
    parallel = run("vllm", args.port, 8, 31000, 2, mode)
    refs = {x["rows"][0]["id"]: x["rows"][0]["sha256"] for x in groups}
    match = sum(row["sha256"] == refs[row["id"]] for row in parallel["rows"])
    print(
        json.dumps(
            {"mode": mode, "isolated": groups, "parallel": parallel, "matches": match}
        ),
        flush=True,
    )


compare("mixed")
compare("fixed")
