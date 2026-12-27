"""Recompute paired accuracy differences from per-response scores (Python + NumPy)."""

import csv
import math
from itertools import combinations
from pathlib import Path

import numpy as np


def mcnemar(a, b):
    n = a + b
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n)


def bootstrap(delta, tasks):
    # Resample questions within each task. Keep all engines and seeds together.
    rng = np.random.default_rng(20261227)
    sums = np.zeros(20000)
    for task in sorted(set(tasks)):
        x = delta[tasks == task]
        values, counts = np.unique(x, return_counts=True)
        sums += rng.multinomial(len(x), counts / len(x), len(sums)) @ values
    return np.percentile(sums * 100 / len(delta), [2.5, 97.5])


def compare():
    from baselines import combine, ENGINES

    engines = ENGINES
    rows, hashes, seeds = {}, {}, {}
    for r in combine():
        q, e, rep = r["id"], r["engine"], int(r["rep"])
        assert (q, e, rep) not in rows
        assert hashes.setdefault(q, r["prompt_sha256"]) == r["prompt_sha256"]
        assert seeds.setdefault((q, rep), r["seed"]) == r["seed"]
        rows[q, e, rep] = r
    ids = sorted(hashes)
    assert len(ids) == 600 and len(rows) == 2400 * len(engines)
    tasks = np.array([q.split("/")[0] for q in ids])
    for reps in [[-1], [1, 2, 3]]:
        print("Replicates", reps)
        scores = {}
        for e in engines:
            items = [[rows[q, e, i] for i in reps] for q in ids]
            x = np.array([[int(r["correct"]) for r in group] for group in items])
            scores[e] = x.mean(axis=1)
            caps = sum(r["finish"] == "length" for group in items for r in group)
            print(
                e,
                "correct",
                x.sum(axis=0),
                "mixed",
                np.sum(np.ptp(x, axis=1) > 0),
                "length",
                caps,
            )
        for label in ["all", *sorted(set(tasks))]:
            mask = np.ones(len(ids), dtype=bool) if label == "all" else tasks == label
            print(
                label,
                mask.sum(),
                "accuracy (%)",
                [round(float(scores[e][mask].mean() * 100), 2) for e in engines],
            )
            for a, b in combinations(engines, 2):
                delta = (scores[a] - scores[b])[mask]
                wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
                print(
                    a,
                    b,
                    "delta (pp)",
                    round(float(delta.mean() * 100), 2),
                    "95% CI",
                    bootstrap(delta, tasks[mask]).round(2),
                    "wins/losses",
                    wins,
                    losses,
                    "McNemar p" if len(reps) == 1 else "sign test p",
                    round(mcnemar(wins, losses), 5),
                )


def thinking_scores(directory):
    with (directory / "thinking.csv").open() as f:
        primary = list(csv.DictReader(f))
    with (directory / "recheck.csv").open() as f:
        extended = list(csv.DictReader(f))

    def key(r):
        return r["config"], r["id"], r["prompt_sha256"], r["seed"]

    assert len(primary) == len({key(r) for r in primary}) == 240
    limited = {
        key(r)
        for r in primary
        if r["id"].startswith("aime") and r["finish"] == "length"
    }
    assert {key(r) for r in extended} == limited and len(extended) == len(limited)
    for config in ["bf16", "q5h"]:
        for task in ["aime25", "aime26", "ifbench"]:

            def select(rows, config=config, task=task):
                return [
                    r
                    for r in rows
                    if r["config"] == config and r["id"].split("/")[0] == task
                ]

            first = select(primary)
            subset = select(extended)
            assert len(first) == (60 if task == "ifbench" else 30)
            print(
                config,
                task,
                "correct",
                sum(int(r["correct"]) for r in first),
                "/",
                len(first),
                "limit",
                sum(r["finish"] == "length" for r in first),
            )
            if subset:
                correct = [int(r["output"]) for r in subset if r["correct"] == "1"]
                print(
                    "  65536 subset",
                    len(correct),
                    "/",
                    len(subset),
                    "correct within 32768",
                    sum(n <= 32768 for n in correct),
                    "limit",
                    sum(r["finish"] == "length" for r in subset),
                )


if __name__ == "__main__":
    compare()
    thinking_scores(Path(__file__).parent)
