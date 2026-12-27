"""Recompute greedy text agreement without storing generated strings."""

import json

from serving import CONFIGS, HERE


def summarize(data):
    isolated = data["isolated"]
    parallel = data["parallel"]
    assert len(isolated) == len(parallel["rows"]) == 16
    assert parallel["concurrency"] == 8
    singles = {}
    for group in isolated:
        assert group["concurrency"] == len(group["rows"]) == 1
        row = group["rows"][0]
        singles[row["id"]] = row
    assert len(singles) == 16
    assert set(singles) == {row["id"] for row in parallel["rows"]}
    mismatches = []
    for row in parallel["rows"]:
        ref = singles[row["id"]]
        assert (
            ref["k"]
            == row["k"]
            == (1 + row["id"] % 4 if data["mode"] == "mixed" else 2)
        )
        for response in (ref, row):
            assert (response["input"], response["output"], response["finish"]) == (
                4096,
                256,
                "length",
            )
            assert response["cached"] in (None, 0)
        key = "token_sha256" if parallel["engine"] == "d2c" else "sha256"
        if row[key] != ref[key]:
            mismatches.append((row["id"], row["k"]))
    assert data["matches"] == 16 - len(mismatches)
    return {
        "mode": data["mode"],
        "matching": data["matches"],
        "requests": 16,
        "mismatches": mismatches,
        "wall_tok_s": round(parallel["output_tok_s"], 2),
    }


if __name__ == "__main__":
    for tag, engine in CONFIGS.items():
        f = HERE / "serving" / f"{tag}-check.jsonl"
        print(engine, summarize(json.loads(f.read_text())))
        if tag.startswith("d"):
            f = HERE / "serving" / f"{tag}-mixed.jsonl"
            print(engine, summarize(json.loads(f.read_text())))
    for line in (HERE / "serving" / "mixed.jsonl").read_text().splitlines():
        print("vLLM NVFP4 (max K=4)", summarize(json.loads(line)))
