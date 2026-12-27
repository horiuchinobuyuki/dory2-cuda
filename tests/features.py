"""Measure Split-K prefix reuse or greedy decoding with token-level output hashes."""

import argparse
import hashlib
import json
import random
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("test", choices=["prefix", "spec"])
parser.add_argument("--port", type=int, default=8080)
args = parser.parse_args()
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def measure(prompt, k, pf, n):
    body = dict(
        prompt=prompt,
        temperature=0,
        top_p=1,
        seed=42,
        num_loops=k,
        prefill_loops=pf,
        prefill_tail_tokens=256,
        ignore_eos=True,
        max_tokens=n,
        return_token_ids=True,
        enable_thinking=False,
    )
    req = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with http.open(req, timeout=300) as f:
        r = json.load(f)
    elapsed = time.monotonic() - start
    c = r["choices"][0]
    ids = c["token_ids"]
    stats = r["dory2_stats"]
    assert (
        len(ids) == n == r["usage"]["completion_tokens"]
        and c["finish_reason"] == "length"
    )
    assert stats["num_loops"] == k and all(isinstance(i, int) and i >= 0 for i in ids)
    return dict(
        k=k,
        prefill=pf,
        input=r["usage"]["prompt_tokens"],
        output=n,
        matched=stats["prefix_matched_tokens"],
        drafted=stats["spec_drafted"],
        accepted=stats["spec_accepted"],
        ttft_ms=stats["ttft_ms"],
        decode_tok_s=stats["decode_tps"],
        wall_s=elapsed,
        token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        replacement="\ufffd" in c["text"],
    )


measure(" warmup" * 32, 2, 2, 16)
if args.test == "prefix":
    for rep in range(3):
        rng = random.Random(613 + rep)
        prefix = "".join(
            " " + rng.choice("white black red yellow gray silver green blue".split())
            for _ in range(16128)
        )
        for group, tail in [("cold", " red"), ("warm", " blue"), ("repeat", " red")]:
            result = measure(prefix + tail * 256, 4, 1, 256)
            assert result["input"] == 16384
            print(json.dumps(dict(rep=rep, group=group, **result)), flush=True)
else:
    tasks = {
        "code": "Write a Python function to merge sorted lists. Include tests for empty and repeated values.\n\n```python\n",
        "json": 'Continue this JSON array through id 25, keeping the city unchanged.\n[{"id":1,"city":"Tokyo"},{"id":2,"city":"Tokyo"},',
        "math": "Explain in detail how to compute the sum of squares from 1 to 100, then prove the formula by induction.\nSolution:",
        "qa": "What causes tides on Earth? Explain the roles of the Moon and the Sun.\nAnswer:",
        "copy": "Copy the following list verbatim.\n"
        + "".join(f"{i}. This is a sentence to copy exactly.\n" for i in range(40))
        + "\nCopy:\n",
    }
    for k in (2, 4):
        for task, prompt in tasks.items():
            for rep in range(3):
                result = measure(prompt, k, k, 256)
                assert result["matched"] == 0
                print(json.dumps(dict(rep=rep, task=task, **result)), flush=True)
