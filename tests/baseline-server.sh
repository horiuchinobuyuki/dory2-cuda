#!/usr/bin/env bash
# Launch one external baseline with a single visible GPU. Use the Dory2 builds
# pinned in BENCHMARKS.md. Both servers bind to loopback only.
set -euo pipefail
engine=${1:?Usage: baseline-server.sh vllm|llama bf16|quantized [8|32|128]}
tier=${2:?Select bf16 or quantized}
batch=${3:-8}
port=${PORT:-8080}
loops=${LOOPS:-2}
case "$batch" in 8|32) ctx=8192 ;; 128) ctx=4608 ;; *) exit 2 ;; esac
case "$loops" in 2|4) ;; *) exit 2 ;; esac
case "$tier" in
  bf16) mode=per_loop; cache=bf16; extra=() ;;
  quantized) mode=last_loop; cache=q8_0; extra=(--kv-cache-dtype fp8) ;;
  *) exit 2 ;;
esac
case "$engine" in
  vllm)
    : "${MODEL:?Point MODEL to the selected BF16 or NVFP4 checkpoint}"
    exec vllm serve "$MODEL" --served-model-name dory --host 127.0.0.1 --port "$port" \
      --dtype bfloat16 --max-model-len "$ctx" --max-num-seqs "$batch" \
      --no-enable-prefix-caching --gpu-memory-utilization 0.65 \
      --hf-overrides "{\"n_recurrent_loops\":$loops,\"recurrent_kv_cache_mode\":\"$mode\"}" \
      "${extra[@]}"
    ;;
  llama)
    : "${GGUF:?Point GGUF to the selected BF16 or Q5_K_M file}"
    exec llama-server -m "$GGUF" --alias dory --host 127.0.0.1 --port "$port" -ngl 999 \
      --ctx-size "$((ctx*batch))" --parallel "$batch" --batch-size 2048 --ubatch-size 512 \
      --cache-type-k "$cache" --cache-type-v "$cache" --flash-attn on --no-context-shift \
      --jinja --cache-ram 0 --override-kv "dory2.num_loops=int:$loops,dory2.recurrent_kv_cache_mode=str:$mode"
    ;;
  *) exit 2 ;;
esac
