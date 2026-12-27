"""Check token-level agreement and summarize all prefix and speculation trials."""

import json
from pathlib import Path
from statistics import median
import csv

HERE = Path(__file__).resolve().parent


def read(tag, mode):
    rows = [
        json.loads(s)
        for s in (HERE / "serving" / f"{tag}-{mode}.jsonl").read_text().splitlines()
    ]
    result = {}
    for r in rows:
        key = (r["k"], r.get("task", r.get("group")), r["rep"])
        assert (
            key not in result
            and r["output"] == 256
            and 0 <= r["accepted"] <= r["drafted"]
        )
        result[key] = r
    return result


def prefix():
    for tag in ["db", "dq"]:
        ref = read(tag, "prefixoff")
        rows = read(tag, "prefix")
        assert (
            rows.keys() == ref.keys()
            and len(rows) == 9
            and not any(r["matched"] for r in ref.values())
        )
        for group in ["cold", "warm", "repeat"]:
            keys = [(4, group, i) for i in range(3)]
            assert all(
                rows[key]["input"] == 16384 and rows[key]["prefill"] == 1
                for key in keys
            )
            yield dict(
                tag=tag,
                group=group,
                ttft_ms=round(median(rows[key]["ttft_ms"] for key in keys), 2),
                min_cached=min(rows[key]["matched"] for key in keys),
                max_cached=max(rows[key]["matched"] for key in keys),
                matches=sum(
                    rows[key]["token_sha256"] == ref[key]["token_sha256"]
                    for key in keys
                ),
                trials=len(keys),
            )


def speculative():
    ref = read("dq", "plain")
    assert len(ref) == 30 and not any(r["drafted"] for r in ref.values())
    for mode in ["plain", "draft", "adaptive", "lookup"]:
        rows = read("dq", mode)
        assert rows.keys() == ref.keys()
        for k in (2, 4):
            for task in ["all", "code", "json", "math", "qa", "copy"]:
                keys = [
                    key
                    for key in rows
                    if key[0] == k and (task == "all" or task == key[1])
                ]
                d = sum(rows[key]["drafted"] for key in keys)
                a = sum(rows[key]["accepted"] for key in keys)
                yield dict(
                    mode=mode,
                    k=k,
                    task=task,
                    trials=len(keys),
                    matches=sum(
                        rows[key]["token_sha256"] == ref[key]["token_sha256"]
                        for key in keys
                    ),
                    drafted=d,
                    accepted=a,
                    acceptance_pct=round(100 * a / d, 2) if d else "",
                    decode_tok_s=round(
                        median(rows[key]["decode_tok_s"] for key in keys), 2
                    ),
                    wall_speedup=round(
                        sum(ref[key]["wall_s"] for key in keys)
                        / sum(rows[key]["wall_s"] for key in keys),
                        3,
                    ),
                )


if __name__ == "__main__":
    for name, func in [("prefix", prefix), ("speculative", speculative)]:
        rows = list(func())
        with (HERE / f"{name}.csv").open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
