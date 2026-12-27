"""Evaluate a local d2c server on 100 LongBench examples. Run in the data directory."""

import argparse
import csv
import hashlib
import json
import re
import string
import sys
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def examples():
    templates = json.loads(
        Path("LongBench/LongBench/config/dataset2prompt.json").read_text()
    )
    with zipfile.ZipFile("data.zip") as archive:
        for name in ("hotpotqa", "qasper"):
            items = [
                json.loads(line)
                for line in archive.read(f"data/{name}.jsonl").splitlines()
            ]
            items.sort(key=lambda x: sha(f"dory2-v1/{name}/test/{x['_id']}"))
            selected = 0
            for item in items[:100]:
                prompt = templates[name].format(**item)
                if len(prompt) > 85000:
                    continue
                yield f"{name}/{item['_id']}", prompt, item["answers"]
                selected += 1
                if selected == 50:
                    break
            assert selected == 50


def tokens(text):
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def score(answer, references):
    pred = tokens(answer)
    if not pred:
        return 0, 0.0
    exact, f1 = 0, 0.0
    for reference in references:
        gold = tokens(reference)
        common = sum((Counter(pred) & Counter(gold)).values())
        exact = max(exact, int(pred == gold))
        f1 = max(f1, 2 * common / (len(pred) + len(gold)))
    return exact, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", choices=["11", "22", "33", "44", "14", "24"])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    early, k = map(int, args.config)
    rows = list(examples())
    with (Path(__file__).resolve().parents[1] / "benchmarks/loops.csv").open() as f:
        expected = {
            r["id"]: r["sha256"]
            for r in csv.DictReader(f)
            if r["config"] == args.config
        }
    if expected != {key: sha(prompt) for key, prompt, _ in rows}:
        raise ValueError("LongBench prompt mismatch")
    if args.verify_only:
        print(len(rows), "verified")
        return
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def evaluate(row):
        key, prompt, refs = row
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "top_p": 1,
            "top_k": 0,
            "repetition_penalty": 1,
            "seed": int(sha(key + "/-1")[:8], 16) % 2147483647,
            "max_tokens": 4096,
            "stream": False,
            "enable_thinking": False,
            "num_loops": k,
            "prefill_loops": early,
            "prefill_tail_tokens": 256,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            json.dumps(body, ensure_ascii=False).encode(),
            {"Content-Type": "application/json"},
        )
        with http.open(req, timeout=7200) as response:
            result = json.load(response)
        stats = result["dory2_stats"]
        assert stats["num_loops"] == k and not stats["prefix_matched_tokens"]
        choice = result["choices"][0]
        answer = (
            (choice["message"].get("content") or "").rsplit("</think>", 1)[-1].strip()
        )
        usage = result["usage"]
        return [
            args.config,
            key,
            sha(prompt),
            usage["prompt_tokens"],
            usage["completion_tokens"],
            choice["finish_reason"],
            *score(answer, refs),
        ]

    writer = csv.writer(sys.stdout)
    writer.writerow(
        ["config", "id", "sha256", "input", "output", "finish", "exact", "f1"]
    )
    with ThreadPoolExecutor(8) as pool:
        writer.writerows(pool.map(evaluate, rows))


if __name__ == "__main__":
    main()
