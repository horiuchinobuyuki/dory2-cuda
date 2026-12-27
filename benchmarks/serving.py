"""Validate the closed-loop measurements and derive per-level metrics."""

import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = {
    "db": "d2c BF16",
    "dq": "d2c Q5H",
    "vb": "vLLM BF16",
    "nv": "vLLM NVFP4",
    "lb": "llama.cpp BF16",
    "lq": "llama.cpp Q5_K_M",
}


def summary(data):
    rows = data["rows"]
    c = data["concurrency"]
    assert len(rows) == data["requests"] == max(8, 2 * c)
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["slot"] for r in rows} == set(range(c))
    for r in rows:
        assert r["input"] == 4096 and r["output"] == 256 and r["finish"] == "length"
        assert r["start"] < r["first"] < r["last"] <= r["end"]
        assert r["cached"] in (None, 0)
        assert r["k"] == 2
        assert math.isclose(
            r["ttft_ms"], 1000 * (r["first"] - r["start"]), abs_tol=1e-5
        )
        assert math.isclose(
            r["tpot_ms"], 1000 * (r["last"] - r["first"]) / 255, abs_tol=1e-5
        )
    elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    span = max(r["last"] for r in rows) - min(r["first"] for r in rows)
    # Count overlapping client decode windows only once.
    active, right = 0.0, 0.0
    for r in sorted(rows, key=lambda r: r["first"]):
        active += max(0, r["last"] - max(right, r["first"]))
        right = max(right, r["last"])
    result = {
        "aggregate_decode_tok_s": 255 * len(rows) / active,
        "C": c,
        "requests": len(rows),
        "output_tok_s": 256 * len(rows) / elapsed,
        "decode_span_tok_s": 255 * len(rows) / span,
    }
    for key in ["ttft_ms", "tpot_ms"]:
        x = sorted(r[key] for r in rows)
        result[key + "_median"] = statistics.median(x)
        result[key + "_p95"] = x[math.ceil(0.95 * len(x)) - 1]
    result["replacement_chars"] = sum(r["replacement"] for r in rows)
    return result


def main():
    table = []
    for tag, label in CONFIGS.items():
        with (HERE / "serving" / (tag + "-c.jsonl")).open() as file:
            data = [json.loads(line) for line in file]
        assert [x["concurrency"] for x in data] == [1, 2, 4, 8, 16, 32]
        for sample in data:
            assert sample["engine"] == (
                "d2c"
                if tag.startswith("d")
                else "vllm"
                if tag in ("vb", "nv")
                else "llama"
            )
            vals = summary(sample)
            table.append(
                {"configuration": label, **{k: round(v, 3) for k, v in vals.items()}}
            )
    with (HERE / "serving.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
