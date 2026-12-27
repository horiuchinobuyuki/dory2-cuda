"""Re-run paired or Thinking evaluations against a local chat server."""

import argparse
import copy
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent import futures
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("engine", choices=["d2c", "llama", "vllm"])
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--thinking", choices=["bf16", "q5h"])
parser.add_argument(
    "--aime-64k", action="store_true", help="Run the AIME subset in recheck.csv"
)
parser.add_argument(
    "--non-jnli", action="store_true", help="Run the 440 questions with Thinking off"
)
parser.add_argument("--verify-only", action="store_true")
parser.add_argument(
    "--jnli-thinking",
    action="store_true",
    help="Run JNLI with Thinking and a 4096-token limit",
)
args = parser.parse_args()
if args.non_jnli and (args.jnli_thinking or args.thinking):
    parser.error("Cannot combine --non-jnli with Thinking")
if args.jnli_thinking and args.thinking:
    parser.error("Choose either JNLI or AIME/IFBench")
if args.thinking and args.engine != "d2c":
    parser.error("Thinking scores are for d2c only")
if args.aime_64k and not args.thinking:
    parser.error("--aime-64k requires --thinking")
port = args.port
base = "http://127.0.0.1:" + str(port)
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, body=None, timeout=7200):
    req = urllib.request.Request(
        base + path,
        None if body is None else json.dumps(body, ensure_ascii=False).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with http.open(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(str(e) + e.read(300).decode(errors="replace"))


def generate(job):
    case, i = job
    k = pf = 2
    engine = args.engine
    seed = (
        int(hashlib.sha256((case["id"] + "/" + str(i)).encode()).hexdigest()[:8], 16)
        % 2147483647
    )
    thinking = case["thinking"]
    body = {
        "messages": [{"role": "user", "content": case["prompt"]}],
        "temperature": 0.0 if i == -1 else 1.0,
        "top_p": 1.0 if i == -1 else 0.95,
        "top_k": 0,
        "seed": seed,
        "max_tokens": case["max_tokens"],
        "stream": False,
    }
    if engine == "d2c":
        body.update(
            num_loops=k,
            prefill_loops=pf,
            prefill_tail_tokens=256,
            enable_thinking=thinking,
            repetition_penalty=1.0,
        )
    else:
        body.update(
            model="dory", chat_template_kwargs={"enable_thinking": thinking}, min_p=0.0
        )
    if engine == "llama":
        body.update(cache_prompt=False, repeat_penalty=1.0)
    if engine == "vllm":
        body.update(repetition_penalty=1.0)
    t = time.monotonic()
    r = request("/v1/chat/completions", body)
    elapsed = time.monotonic() - t
    usage = r["usage"]
    msg = r["choices"][0]["message"]
    text = msg.get("content") or ""
    closed = "</think>" in text
    reasoning = bool(msg.get("reasoning") or msg.get("reasoning_content"))
    if engine == "d2c":
        assert (
            r["dory2_stats"]["num_loops"] == k
            and not r["dory2_stats"]["prefix_matched_tokens"]
        )
    if thinking and not closed and not reasoning:
        text = ""
    elif closed:
        text = text.rsplit("</think>", 1)[-1]
    body.pop("messages")
    return {
        "id": case["id"],
        "prompt_sha256": case["prompt_sha256"],
        "engine": engine,
        "k": k,
        "pf": pf,
        "rep": i,
        "params": body,
        "thinking": thinking,
        "think_closed": closed,
        "reasoning_field": reasoning,
        "usage": usage,
        "finish": r["choices"][0]["finish_reason"],
        "answer": text.strip(),
        "seconds": elapsed,
    }


os.environ["NLTK_DATA"] = str(Path("nltk_data").resolve())
sys.path[:0] = [str(Path("IFBench").resolve())]


@lru_cache(None)
def ifdata():
    import evaluation_lib as ev

    return ev, {
        str(x.key): x for x in ev.read_prompt_list("IFBench/data/IFBench_test.jsonl")
    }


def score(r, gold):
    t = r["id"].split("/")[0]
    a = r["answer"].strip()
    if not a:
        return 0
    if t == "jsquad":
        return int(a in gold)
    if t in ("jcqa", "jnli"):
        return int(a.upper() == gold)
    if t == "ifbench":
        ev, items = ifdata()
        x = copy.deepcopy(items[str(gold)])
        return int(
            ev.test_instruction_following_strict(
                x, {x.prompt: a}
            ).follow_all_instructions
        )
    if t.startswith("aime"):
        m = re.findall(r"\\boxed\{\s*([0-9]{1,3})\s*\}", a)
        if not m:
            m = re.findall(r"^\s*([0-9]{1,3})\s*$", a)
        return int(bool(m) and int(m[-1]) == gold)
    if t == "gsm8k":
        a = a.split("####")[-1].replace(",", "")
        m = re.findall(r"-?\d+(?:\.\d+)?", a)
        return int(bool(m) and Decimal(m[-1]) == Decimal(gold.replace(",", "")))
    raise ValueError(t)


def lines(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


sizes = {
    "jcqa": 200,
    "gsm8k": 120,
    "jnli": 160,
    "jsquad": 120,
    "aime25": 30,
    "aime26": 30,
    "ifbench": 60,
}
rows = []
answers = {}


def add(name, split, items, thinking=False):
    items.sort(key=lambda x: sha(f"dory2-v1/{name}/{split}/{x[0]}"))
    for uid, prompt, gold in items[: sizes[name]]:
        key = f"{name}/{uid}"
        answers[key] = gold
        cap = 32768 if thinking else 256 if name in ("jnli", "jsquad") else 4096
        rows.append(
            {
                "id": key,
                "prompt": prompt,
                "prompt_sha256": sha(prompt),
                "thinking": thinking,
                "max_tokens": cap,
            }
        )


if args.thinking:
    for name, file in [("aime25", "test.jsonl"), ("aime26", "aime2026.jsonl")]:
        add(
            name,
            "test",
            [
                (
                    x["id"],
                    x["problem"]
                    + r" Please reason step by step, and put your final answer in \boxed{}.",
                    int(x["answer"]),
                )
                for x in lines(file)
            ],
            True,
        )
    add(
        "ifbench",
        "test",
        [
            (x["key"], x["prompt"], x["key"])
            for x in lines("IFBench/data/IFBench_test.jsonl")
        ],
        True,
    )
else:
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
    j = Path(".") / "JGLUE/datasets"
    add(
        "jnli",
        "valid",
        [
            (
                x["sentence_pair_id"],
                f"前提：{x['sentence1']}\n仮説：{x['sentence2']}\n前提と仮説の関係を選んでください。\nA. 含意\nB. 矛盾\nC. 中立\n正解の選択肢を英大文字1文字（A〜C）のみで答えてください。",
                {"entailment": "A", "contradiction": "B", "neutral": "C"}[x["label"]],
            )
            for x in lines(j / "jnli-v1.3/valid-v1.3.json")
        ],
    )
    data = []
    for d in json.loads((j / "jsquad-v1.3/valid-v1.3.json").read_text())["data"]:
        qs = [
            (
                q["id"],
                f"本文：{a['context']}\n質問：{q['question']}\n本文から答えに該当する語句をそのまま抜き出し、答えのみを書いてください。",
                list({x["text"] for x in q["answers"]}),
            )
            for a in d["paragraphs"]
            for q in a["qas"]
            if q["answers"]
        ]
        data.extend(qs)
    add("jsquad", "valid", data)

directory = Path(__file__).resolve().parents[1] / "benchmarks"
filename = "thinking.csv" if args.thinking else "paired.csv"
with (directory / filename).open() as f:
    expected = {r["id"]: r["prompt_sha256"] for r in csv.DictReader(f)}
if (
    len(rows) != len(expected)
    or {r["id"]: r["prompt_sha256"] for r in rows} != expected
):
    raise ValueError("Prompt mismatch")
if args.aime_64k:
    with (directory / "recheck.csv").open() as f:
        ids = {r["id"] for r in csv.DictReader(f) if r["config"] == args.thinking}
    rows = [row for row in rows if row["id"] in ids]
    assert len(rows) == len(ids) > 0
    for row in rows:
        row["max_tokens"] = 65536
if args.jnli_thinking:
    rows = [r for r in rows if r["id"].startswith("jnli/")]
    assert len(rows) == 160
    for row in rows:
        row.update(thinking=True, max_tokens=4096)
if args.non_jnli:
    rows = [r for r in rows if not r["id"].startswith("jnli/")]
    assert len(rows) == 440
if args.verify_only:
    print(len(rows), "prompts verified")
    sys.exit(0)


def evaluate(job):
    r = generate(job)
    result = [
        args.thinking or args.engine,
        r["id"],
        r["rep"],
        r["params"]["seed"],
        score(r, answers[r["id"]]),
        r["finish"],
        r["usage"]["prompt_tokens"],
        r["usage"]["completion_tokens"],
    ]

    if args.jnli_thinking:
        answer = r["answer"].upper()
        result.extend(
            [
                r["prompt_sha256"],
                int(not answer),
                answer if answer in ("A", "B", "C") else "-",
                int(r["reasoning_field"]),
                int(r["think_closed"]),
            ]
        )
    return result


writer = csv.writer(sys.stdout)
columns = ["config", "id", "rep", "seed", "correct", "finish", "input", "output"]
if args.jnli_thinking:
    columns.extend(
        ["prompt_sha256", "empty", "prediction", "reasoning_field", "think_closed"]
    )
writer.writerow(columns)
if not args.thinking:
    rows.sort(key=lambda x: sha(x["id"]))
if args.jnli_thinking:
    jobs = [(row, rep) for rep in [-1, 1, 2, 3] for row in rows]
    writer.writerow(evaluate(jobs[0]))
    with futures.ThreadPoolExecutor(128) as pool:
        writer.writerows(pool.map(evaluate, jobs[1:]))
    sys.exit(0)
with futures.ThreadPoolExecutor(
    16 if args.aime_64k else 32 if args.thinking else 8
) as pool:
    for rep in [0] if args.thinking else [-1, 1, 2, 3]:
        writer.writerows(pool.map(evaluate, ((row, rep) for row in rows)))
