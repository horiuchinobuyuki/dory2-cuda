"""Time an already running local server. Usage: speed.py d2c|llama|vllm [K] [port] [input_tokens]."""

import json, random, statistics, sys, time, urllib.request

engine = sys.argv[1]
assert engine in ("d2c", "llama", "vllm")
k = int(sys.argv[2]) if len(sys.argv) > 2 else 2
port = int(sys.argv[3]) if len(sys.argv) > 3 else 8080
input_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 4096
base = f"http://127.0.0.1:{port}"
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, body):
    req = urllib.request.Request(
        base + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with http.open(req, timeout=300) as response:
        return json.load(response)


def raw(i, n):
    rng = random.Random(77777 + i)
    return "".join(
        " "
        + rng.choice(
            "red green blue orange black brown yellow white gray silver".split()
        )
        for _ in range(n)
    )


def one(i, n, out, engine, k, stream=True):
    body = dict(
        prompt=raw(i, n),
        temperature=0.0,
        top_p=1.0,
        seed=42,
        max_tokens=out,
        model="dory",
        ignore_eos=True,
        stream=stream,
    )
    if engine == "d2c":
        body.update(num_loops=k, enable_thinking=False)
    if engine == "llama":
        body.update(cache_prompt=False, repeat_penalty=1.0)
    if engine == "vllm":
        body.update(add_special_tokens=False)
    if not stream:
        r = request("/v1/completions", body)
        u = r["usage"]
        if u["prompt_tokens"] != n or u["completion_tokens"] != out:
            raise ValueError((n, out, u))
        return u
    if stream:
        body.update(stream_options={"include_usage": True})
    req = urllib.request.Request(
        base + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    first = last = usage = reason = None
    start = time.monotonic()
    with http.open(req, timeout=3600) as res:
        for line in res:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj["choices"]:
                if choice.get("text"):
                    last = time.monotonic()
                    if first is None:
                        first = last
                reason = choice.get("finish_reason") or reason
    end = time.monotonic()
    if usage and (usage["prompt_tokens"] != n or usage["completion_tokens"] != out):
        raise ValueError(usage)
    if not first or not last or first == last or reason != "length":
        raise ValueError((first, last, reason))
    return dict(
        index=i,
        ttft=first - start,
        seconds=end - start,
        decode_window=last - first,
        finish=reason,
        usage=usage,
    )


one(9999, input_tokens, 16, engine, k, False)
rows = [one(i, input_tokens, 256, engine, k) for i in range(3)]
if any(not x["usage"] for x in rows):
    raise ValueError("Missing stream usage")
print(
    json.dumps(
        dict(
            engine=engine,
            loops=k,
            rows=rows,
            first_text_ms=statistics.median(r["ttft"] * 1000 for r in rows),
            tokens_per_second=statistics.median(255 / r["decode_window"] for r in rows),
            seconds=statistics.median(r["seconds"] for r in rows),
        ),
        indent=2,
    )
)
