"""Run against an already started loopback server. Inputs and answers stay local."""

import argparse, hashlib, json, urllib.request, re, zipfile
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from statistics import mean

parser = argparse.ArgumentParser()
parser.add_argument("engine", choices=["d2c", "llama", "vllm"])
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--long", action="store_true")
parser.add_argument("--verify-only", action="store_true")
args = parser.parse_args()
manifest = json.loads(Path(__file__).with_name("prompts.json").read_text())
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def lines(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def check(row):
    key, prompt, gold = row
    assert sha(prompt) == manifest["prompts"][key]
    if args.verify_only:
        return 1
    k = 4 if args.long else 2
    body = dict(
        messages=[dict(role="user", content=prompt)],
        temperature=1.0,
        top_p=0.95,
        top_k=0,
        max_tokens=4096,
        seed=int(sha(key + "/0")[:8], 16) % 2147483647,
        stream=False,
    )
    if args.engine == "d2c":
        body.update(num_loops=k, enable_thinking=False, repetition_penalty=1.0)
    else:
        body.update(
            model="dory", chat_template_kwargs={"enable_thinking": False}, min_p=0.0
        )
        if args.engine == "llama":
            body.update(cache_prompt=False, repeat_penalty=1.0)
        else:
            body.update(repetition_penalty=1.0)
    req = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with http.open(req, timeout=1800) as f:
        result = json.load(f)
    if args.engine == "d2c":
        assert (
            result["dory2_stats"]["num_loops"] == k
            and not result["dory2_stats"]["prefix_matched_tokens"]
        )
    choice = result["choices"][0]
    answer = (choice["message"].get("content") or "").rsplit("</think>", 1)[-1].strip()
    if not answer:
        score = 0
    elif key.startswith("jcqa/"):
        score = int(answer.upper() == gold)
    elif key.startswith("gsm8k/"):
        nums = re.findall(r"-?\d+(?:\.\d+)?", answer.split("####")[-1].replace(",", ""))
        score = int(bool(nums) and Decimal(nums[-1]) == Decimal(gold.replace(",", "")))
    else:
        score = max(qa_f1_score(answer, g) for g in gold)
    print(key, score, choice["finish_reason"], result["usage"]["completion_tokens"])
    return score


def add(name, split, rows):
    rows = sorted(
        rows, key=lambda t: sha("dory2-v1/" + name + "/" + split + "/" + str(t[0]))
    )
    tasks = [
        (f"{name}/{i}", p, g)
        for i, p, g in rows
        if f"{name}/{i}" in manifest["prompts"]
    ]
    assert len(tasks) == {"jcqa": 40, "gsm8k": 20, "hotpotqa": 8, "qasper": 8}[name]
    with ThreadPoolExecutor(4 if args.long else 8) as pool:
        values = list(pool.map(check, tasks))
    print(name, len(tasks), "verified" if args.verify_only else mean(values))


if not args.long:
    import pyarrow.parquet as pq

    add(
        "jcqa",
        "valid",
        [
            (
                x["q_id"],
                x["question"]
                + "\n"
                + "\n".join("ABCDE"[i] + ". " + x["choice" + str(i)] for i in range(5))
                + "\n正解の選択肢を英大文字1文字（A〜E）のみで答えてください。",
                "ABCDE"[int(x["label"])],
            )
            for x in lines("JGLUE/datasets/jcommonsenseqa-v1.3/valid-v1.3.json")
        ],
    )
    add(
        "gsm8k",
        "main/test",
        [
            (
                i,
                x["question"]
                + "\nShow your work and write the final number after ####.",
                x["answer"].split("####")[-1].strip(),
            )
            for i, x in enumerate(
                pq.read_table("test-00000-of-00001.parquet").to_pylist()
            )
        ],
    )
else:
    import string
    from collections import Counter

    def qa_f1_score(prediction, gold):
        def tokens(text):
            clean = text.lower().translate(str.maketrans("", "", string.punctuation))
            return Counter(re.sub(r"\b(a|an|the)\b", " ", clean).split())

        left, right = tokens(prediction), tokens(gold)
        common = sum((left & right).values())
        return (
            2 * common / (sum(left.values()) + sum(right.values())) if common else 0.0
        )

    z = zipfile.ZipFile("data.zip")
    templates = json.load(open("LongBench/LongBench/config/dataset2prompt.json"))
    for name in ["hotpotqa", "qasper"]:
        rows = [json.loads(l) for l in z.read("data/" + name + ".jsonl").splitlines()]
        add(
            name,
            "test",
            [(x["_id"], templates[name].format(**x), x["answers"]) for x in rows],
        )
