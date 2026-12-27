"""Join the 440 non-Thinking questions with the 160 Thinking JNLI questions."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINES = (
    "d2c",
    "vllm",
    "llama",
    "d2c-q5h",
    "d2c-fp8",
    "d2c-nvfp4",
    "vllm-nvfp4",
    "llama-q5_k_m",
)


def read(name):
    with (HERE / name).open() as f:
        yield from csv.DictReader(f)


def combine():
    prior = {}
    for source in ("paired.csv", "quantized.csv", "d2c.csv"):
        for r in read(source):
            if source == "paired.csv" and r["engine"].startswith("d2c"):
                continue
            key = r["engine"], r["id"], int(r["rep"])
            assert key not in prior
            prior[key] = r
    data = {}
    expected = {(i, rep) for e, i, rep in prior if e == "vllm"}
    assert len(expected) == 2400
    for (e, i, rep), r in prior.items():
        ref = prior["vllm", i, rep]
        for k in ("prompt_sha256", "seed", "input"):
            assert ref[k] == r[k]
        if not i.startswith("jnli/"):
            data[e, i, rep] = r
    for r in read("jnli.csv"):
        key = r["engine"], r["id"], int(r["rep"])
        assert key not in data and r["id"].startswith("jnli/")
        for k in ("prompt_sha256", "seed"):
            assert prior["vllm", key[1], key[2]][k] == r[k]
        assert 0 < int(r["output"]) <= 4096 and r["prediction"] in {"A", "B", "C", "-"}
        assert (
            r["reasoning_field"] == "1"
            or r["think_closed"] == "1"
            or (r["finish"] == "length" and r["empty"] == "1")
        )
        assert r["prediction"] != "-" or r["correct"] == "0"
        data[key] = r
    assert set(data) == {(e, i, rep) for e in ENGINES for i, rep in expected}
    return list(data.values())


def summarize(rows):
    for e in ENGINES:
        for sampling, reps in [("greedy", [-1]), ("sampling", [1, 2, 3])]:
            for task, count in [
                ("jcqa", 200),
                ("gsm8k", 120),
                ("jsquad", 120),
                ("non_jnli", 440),
                ("jnli", 160),
                ("all", 600),
            ]:
                part = [
                    r
                    for r in rows
                    if r["engine"] == e
                    and int(r["rep"]) in reps
                    and (
                        task == "all"
                        or (task == "non_jnli" and not r["id"].startswith("jnli/"))
                        or r["id"].startswith(task + "/")
                    )
                ]
                assert len(part) == count * len(reps)
                correct = sum(int(r["correct"]) for r in part)
                yield dict(
                    engine=e,
                    decoding=sampling,
                    task=task,
                    correct=correct,
                    responses=len(part),
                    accuracy_pct=f"{100 * correct / len(part):.2f}",
                    length=sum(r["finish"] == "length" for r in part),
                    empty=sum(int(r["empty"]) for r in part),
                )


if __name__ == "__main__":
    results = list(summarize(combine()))
    with (HERE / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
