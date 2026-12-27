# d2c · Dory 2.0 on NVIDIA CUDA

[日本語](README.ja.md) · [Benchmarks](BENCHMARKS.md) · [AMD Strix Halo (d2s)](https://github.com/horiuchinobuyuki/dory2-strix-halo)

**d2c** is a C++20/CUDA inference and LoRA fine-tuning engine for [NVIDIA Nemotron Labs Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16). `d2c-server` provides a CLI and a continuous-batching OpenAI-compatible HTTP API, and `d2c-train` fine-tunes LoRA adapters (SFT and DPO). Neither requires a Python runtime.

Dory 2.0 runs a shared recurrent block K times per token (`K=1..4`). By default, d2c applies a Hadamard transform and quantizes weights to 5 bits on load (`Q5H`, 5.25 bits per quantized weight including scales) with an FP8 `last_loop` KV cache.

![d2c speed and accuracy benchmarks](benchmarks/overview.svg)

- **Single-request and concurrent speed** (RTX PRO 6000 Blackwell Max-Q): At K=2, default `d2c Q5H` decodes at **256.4 tok/s** with **138 ms** TTFT (**1.96×** decode and **45% lower** TTFT than `vLLM NVFP4`, **1.75×** decode and **4.8× lower** TTFT than `llama.cpp Q5_K_M`, **7.6 GiB** peak VRAM; `d2c BF16` also leads `vLLM BF16` on both TTFT and decode). Continuous batching scales `d2c Q5H` to **852.9 tok/s** at concurrency 32 (and **489.8 tok/s** under mixed `K=1..4` requests at concurrency 8), split-K prefill (`K=1→4` or `K=2→4`) cuts 16K TTFT by **37–58%**, and self-speculative decoding (`--loop-draft --adaptive-draft`) accelerates K=4 by **1.58×**.
- **Verified accuracy across 8 configurations**: Across 600 English and Japanese questions (Thinking enabled for JNLI), all BF16 and quantized d2c formats (`BF16`, `Q5H`, `FP8`, `NVFP4`) align with vLLM and llama.cpp (**71.50–72.50%** greedy, **69.83–71.67%** sampling), and Thinking `IFBench` aligns with NVIDIA’s model card (**71.7% BF16 / 76.7% Q5H** vs **72.7%** reported).

## Performance at K=2

Median of three single requests on one RTX PRO 6000 Blackwell Max-Q with 4,096 input and 256 output tokens, sorted by end-to-end completion time. BF16 configurations use BF16 `per_loop` KV caches; quantized configurations use 8-bit `last_loop` KV caches.

| Engine and weights | KV cache | TTFT | Decode | End to end | 600-Q (greedy / sampling) |
| --- | --- | ---: | ---: | ---: | ---: |
| d2c Q5H (default) | FP8 `last_loop` | 138 ms | **256.4 tok/s** | **1.13 s** | 72.00% / **71.67%** |
| d2c NVFP4¹ | FP8 `last_loop` | **114 ms** | 246.9 tok/s | 1.15 s | 72.50% / 69.83% |
| d2c FP8 | FP8 `last_loop` | 143 ms | 215.8 tok/s | 1.33 s | 72.33% / 70.78% |
| d2c BF16 | BF16 `per_loop` | 190 ms | 147.8 tok/s | 1.91 s | 71.50% / 70.33% |
| vLLM NVFP4¹ | FP8 `last_loop` | 251 ms | 130.6 tok/s | 2.20 s | 71.33% / 69.33% |
| vLLM BF16 | BF16 `per_loop` | 222 ms | 117.7 tok/s | 2.39 s | 70.17% / 69.00% |
| llama.cpp Q5_K_M | Q8_0 `last_loop` | 667 ms | 146.2 tok/s | 2.41 s | **73.33%** / 69.94% |
| llama.cpp BF16 | BF16 `per_loop` | 702 ms | 104.6 tok/s | 3.14 s | 71.50% / 70.33% |

¹ NVIDIA’s mixed `searched-3p5gb` checkpoint (NVFP4, MXFP8 and BF16). Only the 160 JNLI questions enable Thinking. See [concurrency scaling, speculative decoding, prefix caching and methodology](BENCHMARKS.md).

## Long-prompt prefill (Split-K)

**For K=4 generation on long prompts, set `--prefill-loops 1` (`K=1→4`, lowest TTFT) or `--prefill-loops 2` (`K=2→4`, safer on multi-hop retrieval) with `--prefill-tail-tokens 256`**, keeping default Q5H weights and the FP8 `last_loop` KV cache.

In our [100-question LongBench sweep](BENCHMARKS.md#long-context) at 16,384 input tokens, `K=1→4` cut TTFT by **58% (1,045 → 434 ms; 52.5% F1, 33% EM)** and `K=2→4` cut TTFT by **37% (1,045 → 655 ms; 55.7% F1, 36% EM)** relative to uniform `K=4` (55.3% F1, 37% EM), while holding decode throughput near 146 tok/s. With radix prefix caching enabled, `K=1→4` 16K TTFT drops from **467 ms** cold to **32 ms** (**14.5×**) on shared-prefix cache hits ([details](BENCHMARKS.md#split-k-prefix-caching)).

Under `last_loop`, tokens ahead of the final 256-token tail retain the Attention KV entries computed at `--prefill-loops` and are not recomputed during `K=4` decoding. `--prefill-loops 1` runs a single unrefined pass over the document body, whereas `--prefill-loops 2` applies one recurrent refinement pass to every prefix token and better preserves full `K=4` accuracy when answers depend on multi-hop synthesis across a long document (on an expanded 200-question LongBench set, `K=1→4` trailed `K=4` by ~4.3 F1 points while `K=2→4` stayed within 1.8 points). Benchmark `--prefill-loops 1`, `2` and `0` (uniform `K`) on your own prompts to pick the right latency–quality trade-off.

After [building d2c](#build) and [downloading the model](#cli), start `d2c-server` as shown below and **set `"num_loops": 4` in each API request** (requests default to K=2):

```sh
# Use --prefill-loops 1 for lowest TTFT, or 2 for multi-hop retrieval accuracy
./build/d2c-server serve "$MODEL" --ctx 49152 --max-batch 8 \
  --precision q5h --kv-precision fp8 --kv-mode last_loop \
  --prefill-loops 1 --prefill-tail-tokens 256
```

Prompts of up to 256 tokens use K=4 throughout. Shared prefixes ahead of the final 256 tokens are cached and reused across requests.

## Build

Use Linux x86-64 with CUDA Toolkit 12.8 or later (tested with 13.5), a C++20 compiler, CMake 3.24+ and Ninja. The example targets Blackwell (`120a`); use `89` for Ada or `"89;120a"` for both.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DD2C_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

## CLI

Download the BF16 checkpoint with the Hugging Face CLI or set `MODEL` to an existing local directory.

```sh
export MODEL="$HOME/models/dory2-bf16"
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --local-dir "$MODEL"
./build/d2c-server generate "$MODEL" --prompt 'What is the capital of Japan?' --max-tokens 32
```

## OpenAI-compatible API

> **Experimental. Never expose this inference server to the internet.** It binds to `127.0.0.1` without authentication or TLS. Do not forward the port or use a tunnel.

```sh
./build/d2c-server serve "$MODEL"
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16","messages":[{"role":"user","content":"What is 2 + 2?"}],"num_loops":4,"max_tokens":32}'
```

Chat requests accept `num_loops` (1–4, mixed per request within continuous batches), `enable_thinking`, `lora_adapter` and `stream` for SSE streaming. Other endpoints include `GET /v1/models`, `POST /v1/completions` and `GET /health`. The HTTP server rejects requests with an `Origin` header.

## LoRA fine-tuning

> **Experimental.** `d2c-train` has only undergone short smoke-level verification (`tests/training/smoke.sh`); full training validation across datasets, hyperparameters and long runs is not yet complete. Check loss progression and held-out outputs before relying on trained adapters.

`d2c-train` freezes the base model and trains LoRA adapters with supervised fine-tuning (SFT) or direct preference optimization (DPO), exporting Hugging Face PEFT directories that `d2c-server` can serve concurrently via `--lora NAME=DIR`. Examples use K=2 and sample JSONL datasets in [tests/training](tests/training):

```sh
mkdir -p output
./build/d2c-train --model-dir "$MODEL" --precision bf16 --loops 2 \
  --objective sft --dataset tests/training/sft_smoke.jsonl \
  --lora-rank 16 --lora-alpha 32 --max-steps 24 --warmup-steps 3 --lr 3e-4 \
  --micro-batch-tokens 2048 --grad-accum 1 \
  --output output/sft.d2ca --export-peft output/sft

./build/d2c-train --model-dir "$MODEL" --precision bf16 --loops 2 \
  --objective dpo --dataset tests/training/dpo_smoke.jsonl --precompute-ref \
  --lora-rank 16 --lora-alpha 32 --max-steps 24 --warmup-steps 3 --lr 3e-4 \
  --micro-batch-tokens 2048 --grad-accum 2 --dpo-beta 0.2 --dpo-sft-weight 0.5 \
  --output output/dpo.d2ca --export-peft output/dpo

./build/d2c-server serve "$MODEL" --lora sft=output/sft --lora dpo=output/dpo
```

Pass `--precision q5h` (with the BF16 checkpoint) or `--precision nvfp4` (with the official NVFP4 checkpoint) for QLoRA training, and set `"lora_adapter": "sft"` or `"dpo"` per API request. Functional smoke test: `MODEL="$MODEL" bash tests/training/smoke.sh`.

## Options

| Option | Default | Purpose |
| --- | --- | --- |
| `--precision` | `q5h` | Weight format (`q5h`, `q5h_hq`, `fp8`, `nvfp4`, `bf16`) |
| `--kv-precision` | `fp8` | KV cache format (`fp8`, `bf16`, `q4h`) |
| `--kv-mode` | `last_loop` | Keep the final loop’s KV cache, or use `per_loop` for independent caches |
| `--ctx` | `16384` | Maximum tokens per sequence, including output |
| `--max-batch` | `8` | Concurrent sequences for `serve` (fixed at 1 for `generate`) |
| `--loops` | `2` | Loop count for `generate` (1–4) |
| `--max-loops` | `4` | Maximum loop count |
| `--loop-draft` | off | Self-speculative decoding using K=1 draft steps (`--adaptive-draft` varies draft length) |
| `--prompt-lookup` | off | N-gram prompt-lookup speculative decoding |

With `--ctx 16384 --max-batch 8`, peak VRAM observed during startup and single-request inference on the RTX PRO 6000 Blackwell Max-Q was **7.6 GiB** with defaults and **17.4 GiB** with BF16 weights and a BF16 `per_loop` KV cache.

## Local checks

Run on an idle GPU as each script starts its own temporary `d2c-server` process. The benchmark uses Python 3 and the HTTP smoke test uses curl.

```sh
tests/bench-local.sh "$MODEL"
tests/smoke-http.sh "$MODEL"
```

## License

[MIT](LICENSE). Model weights are distributed separately by NVIDIA under their own license terms.
