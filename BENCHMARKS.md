# d2c benchmarks

[日本語](BENCHMARKS.ja.md) · [README](README.md)

Each engine runs on a single NVIDIA RTX PRO 6000 Blackwell Max-Q GPU (96 GB, 300 W) with CUDA Toolkit 13.5 and driver 595.112.07.

![d2c speed and accuracy benchmarks](benchmarks/overview.svg)

## Long context

**Split-K prefill cut 16,384-token TTFT by 37% (`K=2→4`, 1,045 → 655 ms) to 58% (`K=1→4`, 1,045 → 434 ms) relative to uniform `K=4`.** Keeping the final 256 tokens and decoding at K=4 preserved uniform K=4 F1 at `K=2→4` (55.7% F1, 36% exact match vs 55.3% F1, 37% exact match at `4→4`) and recovered most of uniform K=1’s accuracy gap at `K=1→4` (52.5% vs 48.9% F1).

All rows use Q5H weights and an FP8 KV cache in `last_loop` mode. Prefix K applies to all but the final 256 prompt tokens; tail K applies to those tokens and decoding.

| Prefix K | Tail K | TTFT 4K (ms) | 4K (tok/s) | TTFT 16K (ms) | 16K (tok/s) | Exact match | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 95 | 375.8 | 412 | 348.8 | 30% | 48.9% |
| 2 | 2 | 138 | 257.4 | 618 | 237.9 | 36% | 56.2% |
| 3 | 3 | 184 | 196.2 | 830 | 181.4 | 36% | 53.4% |
| 4 | 4 | 232 | 158.5 | 1,045 | 146.3 | 37% | 55.3% |
| 1 | 4 | 115 | 158.3 | 434 | 146.5 | 33% | 52.5% |
| 2 | 4 | 160 | 158.4 | 655 | 146.2 | 36% | 55.7% |

The timing inputs contain 4,096 or 16,384 tokens with prefix caching disabled (`--no-prefix-cache`). For accuracy we use 50 HotpotQA and 50 Qasper questions from LongBench (1,908–17,572 input tokens), with one greedy response per question. Exact match and token F1 use the best reference after normalizing case, punctuation, articles and whitespace.

[Individual timings](benchmarks/loop-timings.json) · [Per-question scores](benchmarks/loops.csv)

Split-K prefill pairs with `last_loop` so tail and decode steps read a single shared prefix KV cache (`per_loop` cache agreement is tested in [Split-K prefix caching](#split-k-prefix-caching); an earlier [eight-question `per_loop` sample](benchmarks/scores.json) is also archived). Because prefix tokens keep the Attention KV entries computed at `Prefix K` without recomputation during `K=4` decoding, `1→4` gives the lowest TTFT while `2→4` adds one recurrent refinement pass over the document body—helpful on harder multi-hop retrieval (on an expanded 200-question LongBench evaluation, `1→4` trailed `4→4` by ~4.3 F1 points whereas `2→4` stayed within 1.8 points). Benchmark `--prefill-loops 1`, `2` and `0` on representative prompts for your workload.

## Engine comparison at K=2

With BF16 weights and `per_loop` KV caches at 4,096 input tokens, `d2c BF16` lowered TTFT by 14% relative to `vLLM BF16` (190 vs 222 ms), decoded 26% faster (147.8 vs 117.7 tok/s) and finished 256 tokens 0.48 s sooner. Across quantized weights with 8-bit `last_loop` KV caches, `d2c Q5H` decoded **1.96×** faster with **45% lower** TTFT than `vLLM NVFP4` and **1.75×** faster with **4.8× lower** TTFT than `llama.cpp Q5_K_M`, while `d2c NVFP4` reached **114 ms** TTFT and **246.9 tok/s** on the same mixed NVIDIA checkpoint.

| Engine | Weights | KV cache | TTFT | Decode | End to end |
| --- | --- | --- | ---: | ---: | ---: |
| d2c | Q5H (default) | FP8 `last_loop` | 138 ms | **256.4 tok/s** | **1.13 s** |
| d2c | NVFP4 + MXFP8 + BF16 | FP8 `last_loop` | **114 ms** | 246.9 tok/s | 1.15 s |
| d2c | FP8 | FP8 `last_loop` | 143 ms | 215.8 tok/s | 1.33 s |
| d2c | BF16 | BF16 `per_loop` | 190 ms | 147.8 tok/s | 1.91 s |
| vLLM | NVFP4 + MXFP8 + BF16 | FP8 `last_loop` | 251 ms | 130.6 tok/s | 2.20 s |
| vLLM | BF16 | BF16 `per_loop` | 222 ms | 117.7 tok/s | 2.39 s |
| llama.cpp | Q5_K_M | Q8_0 `last_loop` | 667 ms | 146.2 tok/s | 2.41 s |
| llama.cpp | BF16 | BF16 `per_loop` | 702 ms | 104.6 tok/s | 3.14 s |

- All rows above run on the same physical GPU. The 8-bit KV cache uses FP8 in d2c and vLLM and blockwise Q8_0 in llama.cpp.
- `per_loop` keeps a separate KV cache per loop; `last_loop` retains only the final loop’s keys and values.
- Timings are medians of three single requests to `/v1/completions` after warmup, generating 256 greedy tokens from seeded sequences of color words. TTFT ends at the first nonempty SSE text chunk; decode throughput divides 255 by the first-to-last text interval.
- Prefix reuse, speculative decoding, Thinking and LoRA are disabled for speed runs. [Per-request timings](benchmarks/serving) · [Earlier dual-GPU BF16 timings](benchmarks/timings.json)

## Accuracy on 600 English and Japanese questions

Each cell reports `greedy / sampling` (one greedy response and three draws per question). The 440 Thinking-off questions score the selected option on JCommonsenseQA (200), the final number on GSM8K (120) and exact match on JSQuAD (120).

The 160 JNLI questions (35 entailment, 41 contradiction, 84 neutral) enable Thinking with a 4,096-token budget including reasoning, scoring the separate content field or text after the last `</think>`. Empty outputs (typically truncated inside `<think>`) and answers outside A/B/C count as incorrect; denominators for JNLI counts are `160 / 480`.

| Configuration | All 600 | Non-JNLI 440 | JNLI (Thinking) | JNLI at limit | JNLI empty |
| --- | ---: | ---: | ---: | ---: | ---: |
| d2c Q5H | 72.00% / 71.67% | 78.18% / 77.88% | 55.00% / 54.58% | 44 / 143 | 44 / 143 |
| d2c NVFP4 | 72.50% / 69.83% | 78.86% / 76.14% | 55.00% / 52.50% | 36 / 144 | 36 / 144 |
| d2c FP8 | 72.33% / 70.78% | 78.86% / 76.89% | 54.38% / 53.96% | 44 / 140 | 44 / 140 |
| d2c BF16 | 71.50% / 70.33% | 78.41% / 77.05% | 52.50% / 51.88% | 56 / 177 | 56 / 177 |
| vLLM NVFP4 | 71.33% / 69.33% | 77.27% / 75.53% | 55.00% / 52.29% | 47 / 165 | 47 / 165 |
| vLLM BF16 | 70.17% / 69.00% | 79.32% / 76.21% | 45.00% / 49.17% | 70 / 196 | 69 / 196 |
| llama.cpp Q5_K_M | 73.33% / 69.94% | 79.32% / 76.59% | 56.88% / 51.67% | 43 / 164 | 43 / 164 |
| llama.cpp BF16 | 71.50% / 70.33% | 78.64% / 76.67% | 51.88% / 52.92% | 54 / 162 | 54 / 162 |

Run `python3 benchmarks/baselines.py` to rebuild [summary.csv](benchmarks/summary.csv) from non-JNLI rows in [d2c.csv](benchmarks/d2c.csv), [paired.csv](benchmarks/paired.csv) and [quantized.csv](benchmarks/quantized.csv) joined with [jnli.csv](benchmarks/jnli.csv). Run `python3 benchmarks/compare.py` (requires NumPy) for task-stratified paired 95% bootstrap intervals.

## Math and instruction following with Thinking

At K=2, we score one response per question using integer answers for AIME and the official strict prompt-level evaluator for IFBench.

| Dataset | NVIDIA | d2c BF16 | d2c Q5H |
| --- | ---: | ---: | ---: |
| AIME 2025 | 91.4% | 22/30 (73.3%) | 25/30 (83.3%) |
| AIME 2026 | 89.6% | 23/30 (76.7%) | 24/30 (80.0%) |
| IFBench | 72.7% | 43/60 (71.7%) | 46/60 (76.7%) |

On AIME, 13 of 60 BF16 responses and 9 of 60 Q5H responses hit the 32,768-token limit before returning a final answer and counted as incorrect. These decode-dominated evaluations were not re-run after the prefill kernel update, which left decode kernels unchanged. [NVIDIA (NeMo Gym / Evaluator SDK)](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/main/README.md#benchmarks) · [CSV](benchmarks/thinking.csv)

## Throughput by concurrency

Each inference server is configured with 32 slots (`K=2`, Thinking, speculative decoding, prefix reuse and LoRA disabled). Clients keep `C` greedy requests in flight (4,096 input and 256 output tokens).

![Aggregate decode throughput and TTFT P95](benchmarks/scaling.svg)

| C | d2c BF16 | d2c Q5H | vLLM BF16 | vLLM NVFP4 | llama.cpp BF16 | llama.cpp Q5_K_M |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 147.7 | **256.4** | 114.8 | 130.0 | 102.4 | 146.4 |
| 2 | 221.2 | **322.7** | 184.5 | 227.1 | 149.8 | 230.6 |
| 4 | 366.3 | **529.1** | 326.3 | 403.6 | 182.2 | 246.9 |
| 8 | 513.5 | **677.2** | 470.6 | 515.8 | 192.9 | 247.6 |
| 16 | 636.6 | **778.9** | 618.3 | 647.4 | 217.7 | 273.8 |
| 32 | 708.8 | **852.9** | 728.5 | 736.1 | 266.9 | 303.9 |

Values are aggregate decode tok/s (generated tokens after each response’s first token divided by the union of active decode intervals). End-to-end output tok/s including prefill and queueing is recorded in [serving.csv](benchmarks/serving.csv).

<details>
<summary>Median and P95 TTFT and TPOT (milliseconds)</summary>

| Configuration | C | Requests | Median TTFT | P95 TTFT | Median TPOT | P95 TPOT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d2c BF16 | 1 | 8 | 194.07 | 195.22 | 6.77 | 6.78 |
| d2c BF16 | 2 | 8 | 364.56 | 551.12 | 8.05 | 8.22 |
| d2c BF16 | 4 | 8 | 733.88 | 882.82 | 8.73 | 10.31 |
| d2c BF16 | 8 | 16 | 1105.37 | 1878.10 | 11.82 | 14.68 |
| d2c BF16 | 16 | 32 | 1427.79 | 3891.49 | 20.37 | 23.92 |
| d2c BF16 | 32 | 64 | 1544.85 | 7492.33 | 39.83 | 41.03 |
| d2c Q5H | 1 | 8 | 151.81 | 153.65 | 3.90 | 3.90 |
| d2c Q5H | 2 | 8 | 318.53 | 470.65 | 5.46 | 5.68 |
| d2c Q5H | 4 | 8 | 570.25 | 679.30 | 5.93 | 7.04 |
| d2c Q5H | 8 | 16 | 867.45 | 1467.10 | 8.89 | 11.05 |
| d2c Q5H | 16 | 32 | 1133.06 | 3079.75 | 16.83 | 19.51 |
| d2c Q5H | 32 | 64 | 1217.14 | 5935.61 | 33.48 | 34.30 |
| vLLM BF16 | 1 | 8 | 239.56 | 241.70 | 8.70 | 8.76 |
| vLLM BF16 | 2 | 8 | 355.48 | 473.18 | 10.36 | 10.84 |
| vLLM BF16 | 4 | 8 | 817.72 | 946.38 | 9.90 | 12.16 |
| vLLM BF16 | 8 | 16 | 1311.49 | 1896.25 | 11.85 | 16.42 |
| vLLM BF16 | 16 | 32 | 1659.37 | 3819.47 | 19.67 | 24.29 |
| vLLM BF16 | 32 | 64 | 1948.28 | 7469.29 | 37.43 | 40.96 |
| vLLM NVFP4 | 1 | 8 | 257.42 | 258.25 | 7.69 | 7.69 |
| vLLM NVFP4 | 2 | 8 | 438.17 | 513.85 | 8.50 | 8.78 |
| vLLM NVFP4 | 4 | 8 | 953.39 | 1035.33 | 8.36 | 10.35 |
| vLLM NVFP4 | 8 | 16 | 1483.26 | 2086.71 | 10.51 | 14.53 |
| vLLM NVFP4 | 16 | 32 | 2070.12 | 4199.42 | 17.42 | 23.62 |
| vLLM NVFP4 | 32 | 64 | 2124.83 | 8303.07 | 36.82 | 40.07 |
| llama.cpp BF16 | 1 | 8 | 746.97 | 758.75 | 9.77 | 9.79 |
| llama.cpp BF16 | 2 | 8 | 1289.81 | 1397.60 | 12.23 | 13.16 |
| llama.cpp BF16 | 4 | 8 | 1902.59 | 2756.73 | 17.67 | 19.91 |
| llama.cpp BF16 | 8 | 16 | 2198.99 | 5780.15 | 37.59 | 43.71 |
| llama.cpp BF16 | 16 | 32 | 2477.34 | 11249.55 | 61.09 | 72.02 |
| llama.cpp BF16 | 32 | 64 | 2556.45 | 21496.71 | 111.10 | 113.51 |
| llama.cpp Q5_K_M | 1 | 8 | 678.31 | 679.18 | 6.83 | 6.84 |
| llama.cpp Q5_K_M | 2 | 8 | 1231.56 | 1344.40 | 7.67 | 8.50 |
| llama.cpp Q5_K_M | 4 | 8 | 1861.79 | 2708.96 | 12.06 | 14.24 |
| llama.cpp Q5_K_M | 8 | 16 | 2093.85 | 5575.23 | 28.67 | 34.15 |
| llama.cpp Q5_K_M | 16 | 32 | 2261.26 | 10870.47 | 48.29 | 55.96 |
| llama.cpp Q5_K_M | 32 | 64 | 2456.49 | 20839.24 | 97.72 | 98.87 |

Each client sends its next request upon completion. TPOT (time per output token) divides the first-to-last text interval by 255. Nearest-rank P95 equals the maximum on rows with 16 or fewer requests.

</details>

### Mixed-K continuous batching and output agreement at concurrency 8

We compared 16 greedy requests (4,096 input and 256 output tokens) at `C=8` against isolated `C=1` runs (SHA-256 over token IDs for d2c and text for vLLM and llama.cpp; batching reductions can flip near-tie argmax steps over 256 tokens). Mixed-K cycles `K=1..4` across concurrent requests; the last column reports total output tok/s including prefill.

| Configuration | Fixed K=2 exact matches | Mixed K=1..4 exact matches | Mixed-K output tok/s |
| --- | ---: | ---: | ---: |
| d2c BF16 | 13/16 | 14/16 | 356.9 |
| **d2c Q5H** | 12/16 | 9/16 | **489.8** |
| vLLM BF16 | 13/16 | — | — |
| vLLM NVFP4 | 14/16 | 14/16 | 298.1 |
| llama.cpp BF16 | 16/16 | — | — |
| llama.cpp Q5_K_M | 13/16 | — | — |

Mixed-K on vLLM NVFP4 launched with `n_recurrent_loops=4` (fixing `K=2` on that server gave 12/16 matches and 488.7 tok/s). This llama.cpp build fixes K at model load. Zero UTF-8 replacement characters occurred across all concurrency runs.

## Split-K prefix caching

With 16,384 input tokens, the first 16,128 tokens run at K=1 and the final 256 tokens plus 256 decoded tokens run at K=4. Each of three groups issues a cold request, a second request with a different 256-token suffix (reusing 98.44% of the prompt from the radix cache), and a full repeat, verifying exact token-ID agreement against `--no-prefix-cache`.

| Configuration | Cold TTFT | Changed-suffix TTFT | Repeat TTFT | Exact matches vs. cache off |
| --- | ---: | ---: | ---: | ---: |
| d2c BF16 (`per_loop`) | 645.1 ms | 56.2 ms (**11.5×**) | 56.9 ms | 9/9 |
| **d2c Q5H (`last_loop`)** | **467.4 ms** | **32.2 ms (14.5×)** | **32.1 ms** | **9/9** |

## Speculative decoding

Evaluated at concurrency 1 with `Q5H` and FP8 `last_loop` across five task types (code, JSON, math, QA and copying; three prompts each, 256 greedy tokens with EOS ignored). Speedup divides total baseline wall time by speculative wall time. Batched multi-token verification uses Tensor Core GEMM rather than single-row GEMV, so near-tie logits over 256 steps can diverge from non-speculative rollouts (`Matches` counts full 256-token byte-identical sequences).

| Method | K | Wall speedup | Median decode | Token acceptance | Full-sequence matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--loop-draft` | 2 | 1.15× | 283.5 tok/s | 93.2% | 6/15 |
| `--loop-draft` | 4 | **1.47×** | 229.1 tok/s | 90.5% | 6/15 |
| `--loop-draft --adaptive-draft` | 2 | 1.15× | 280.7 tok/s | 88.3% | 6/15 |
| `--loop-draft --adaptive-draft` | 4 | **1.58×** | 243.8 tok/s | 87.5% | 6/15 |
| `--prompt-lookup` | 2 | **1.51×** | 351.6 tok/s | 43.7% | 6/15 |
| `--prompt-lookup` | 4 | 1.43× | 188.4 tok/s | 39.9% | 9/15 |

[Per-task speculative results](benchmarks/speculative.csv) · [Prefix cache results](benchmarks/prefix.csv)

## Reproduction

Use the [BF16 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be) for `d2c` (`bf16`, `q5h`, `fp8`) and [NVIDIA’s mixed NVFP4 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/tree/f022d0a377748caa0442ee6b008d2b7f1113a7d2) for `--precision nvfp4` and `vLLM NVFP4`.

```sh
# Long-context timing (K=1 prefix, K=4 tail/decode; set --prefill-loops 0 for fixed K)
./build/d2c-server serve "$MODEL" --ctx 49152 --max-batch 8 --no-prefix-cache \
  --precision q5h --kv-precision fp8 --kv-mode last_loop --prefill-loops 1 --prefill-tail-tokens 256
python3 tests/speed.py d2c 4 8080 4096
python3 tests/speed.py d2c 4 8080 16384
```

Place the [LongBench](https://github.com/THUDM/LongBench) checkout in `LongBench/` alongside [data.zip](https://huggingface.co/datasets/THUDM/LongBench) at the [pinned revisions](tests/prompts.json) and run `python3 /path/to/tests/loop_quality.py 14` (`11`, `22`, `33`, `44`, `14` or `24`, matching `d2c-server --prefill-loops`).

<details>
<summary>d2c concurrency, prefix cache, speculative and accuracy commands</summary>

Restart `d2c-server` with the flags shown in each comment block:

```sh
# Single-request K=2 speed & 440 Thinking-off questions (--ctx 8192 --max-batch 8 --no-prefix-cache)
python3 tests/speed.py d2c 2 8080
(cd "$DATA" && python3 "$OLDPWD/tests/accuracy.py" d2c --non-jnli)

# JNLI with Thinking (--ctx 4608 --max-batch 128 --no-prefix-cache)
(cd "$DATA" && python3 "$OLDPWD/tests/accuracy.py" d2c --jnli-thinking)

# Concurrency sweep & C=8 agreement (--ctx 8192 --max-batch 32 --no-prefix-cache)
python3 tests/concurrency.py d2c
python3 tests/parity.py d2c
python3 tests/parity.py d2c --mixed

# Split-K prefix cache (--ctx 32768 --max-batch 8, with and without --no-prefix-cache)
python3 tests/features.py prefix

# Speculative decoding (--ctx 8192 --max-batch 8 --no-prefix-cache, Q5H;
# repeat with --loop-draft, --loop-draft --adaptive-draft, and --prompt-lookup)
python3 tests/features.py spec
python3 benchmarks/features.py
```

</details>

<details>
<summary>vLLM and llama.cpp BF16 / quantized builds and commands</summary>

Use the [CUDA build of llama.cpp](https://github.com/shan18/llama.cpp/commit/957aeb2e512bf105175ef5992d61d4e1842c9755) with the [BF16 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9), quantized to `Q5_K_M` (5.88 bits/weight) via `llama-quantize "$BF16_GGUF" q5.gguf Q5_K_M 6`. The vLLM image is `vllm/vllm-openai:v0.34.0` with Dory 2 support backported from [PR #69214](https://github.com/vllm-project/vllm/pull/69214) (`46aa641`), using Marlin for `searched-3p5gb` NVFP4/MXFP8 tensors (online `--quantization fp8` on the BF16 checkpoint is rejected by the loader).

Run one inference server at a time (`tests/baseline-server.sh` wraps both BF16 and quantized launch flags for 8, 32 or 128 slots):

```sh
export GGUF="$PWD/q5.gguf"
export MODEL="$NVFP4_DIR"
export ENGINE=vllm  # vllm | llama

tests/baseline-server.sh "$ENGINE" quantized 8
python3 tests/speed.py "$ENGINE" 2 8080
(cd "$DATA" && python3 "$OLDPWD/tests/accuracy.py" "$ENGINE" --non-jnli)

# Restart with 32 slots for concurrency, then 128 slots for JNLI Thinking
tests/baseline-server.sh "$ENGINE" quantized 32
python3 tests/concurrency.py "$ENGINE" > run.jsonl
python3 tests/parity.py "$ENGINE" > parity.jsonl

tests/baseline-server.sh "$ENGINE" quantized 128
(cd "$DATA" && python3 "$OLDPWD/tests/accuracy.py" "$ENGINE" --jnli-thinking)

# vLLM mixed-K (LOOPS=4 tests/baseline-server.sh vllm quantized 32)
python3 tests/mixed.py > mixed.jsonl
python3 benchmarks/check_outputs.py
```

</details>

<details>
<summary>Datasets for the 600 questions and Thinking evaluation</summary>

- Install PyArrow and place [JGLUE](https://github.com/yahoojapan/JGLUE/tree/6f071c09316baae89c3d083a90985b4b1cb9968c) in `JGLUE/` and `test-00000-of-00001.parquet` (`main` split) from [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) in the data directory.
- For Thinking (AIME / IFBench), add `test.jsonl` from [AIME 2025](https://huggingface.co/datasets/math-ai/aime25/tree/563bb8404243c5f09de6ec262f2db674fe5bce9b), `aime2026.jsonl` from [AIME 2026](https://huggingface.co/datasets/math-ai/aime26/tree/79037aebdb6580008fb960d17cb21fd3099083e3) and the [IFBench](https://github.com/allenai/IFBench/tree/36e538d6c7fd293a810c662db36f2e359f87855d) checkout in `IFBench/` with its dependencies and NLTK `punkt`, `punkt_tab`, `stopwords` and `averaged_perceptron_tagger_eng` in `nltk_data/`.
- Launch `d2c-server` for AIME / IFBench with `--ctx 34816 --max-batch 32 --max-loops 2 --no-prefix-cache` (`--precision bf16 --kv-precision bf16 --kv-mode per_loop` for `bf16`, or defaults for `q5h`; [recheck.csv](benchmarks/recheck.csv) uses `--aime-64k` with `--ctx 67584 --max-batch 16`).
- LongBench and Thinking-off evaluations use up to 8 concurrent requests (output limit 256 for JSQuAD and 4,096 otherwise). Sampling, including Thinking, uses temperature 1, top-p 0.95, top-k 0 and no repetition penalty.

```sh
python3 /path/to/tests/accuracy.py d2c --verify-only
python3 /path/to/tests/accuracy.py d2c --thinking bf16 --verify-only
```

</details>

Run `python3 benchmarks/baselines.py`, `python3 benchmarks/serving.py`, `python3 benchmarks/compare.py`, `python3 benchmarks/plot.py` and `python3 benchmarks/scaling.py` to regenerate all summary CSVs and SVG charts from the committed run logs.
