#!/usr/bin/env bash
# Self-contained end-to-end training & PEFT load smoke test for d2c-train + d2c-server.
#   1. CUDA backward kernel parity selftest (17/17)
#   2. Full 52-layer block-isolated grad check (K=1 & K=2)
#   3. QLoRA SFT (K=2) + PEFT export
#   4. KL-regularized SFT (--kl-beta 0.02 --precompute-ref)
#   5. Prefix-Sharing DPO (K=2, --precompute-ref) + PEFT export
#   6. Live d2c-server PEFT load E2E (Base vs SFT LoRA exact recall & DPO LoRA unseen-prompt shift)
#
# Usage:
#   MODEL=/path/to/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 bash tests/training/smoke.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build}"
TRAIN_BIN="${TRAIN_BIN:-$BUILD_DIR/d2c-train}"
SERVER_BIN="${SERVER_BIN:-$BUILD_DIR/d2c-server}"
MODEL="${MODEL:-}"
PRECISION="${PRECISION:-bf16}"
PORT="${PORT:-38295}"

if [[ -z "$MODEL" ]]; then
  echo "ERROR: Please set MODEL=/path/to/Dory2.0-4B-BF16 (or NVFP4) before running." >&2
  exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/d2c_train_smoke.XXXXXX")"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

echo "=== [1/6] CUDA Backward Kernel Parity Self-Test (17/17) ==="
"$TRAIN_BIN" --selftest

echo "=== [2/6] Full 52-Layer Block-Isolated Gradient Check (K=1 & K=2) ==="
"$TRAIN_BIN" --model-dir "$MODEL" --precision "$PRECISION" --loops 1 --check-grad
"$TRAIN_BIN" --model-dir "$MODEL" --precision "$PRECISION" --loops 2 --check-grad

echo "=== [3/6] QLoRA SFT (K=2, r=16) + PEFT Export ==="
"$TRAIN_BIN" \
  --model-dir "$MODEL" --precision "$PRECISION" --objective sft \
  --dataset "$ROOT_DIR/tests/training/sft_smoke.jsonl" \
  --loops 2 --lora-rank 16 --lora-alpha 32 \
  --micro-batch-tokens 2048 --grad-accum 1 --max-steps 24 --lr 3e-4 --warmup-steps 3 \
  --log-every 6 \
  --output "$TMP_DIR/sft.d2ca" --export-peft "$TMP_DIR/sft_peft"

echo "=== [4/6] KL-Regularized SFT (--kl-beta 0.02 --precompute-ref) ==="
"$TRAIN_BIN" \
  --model-dir "$MODEL" --precision "$PRECISION" --objective sft \
  --dataset "$ROOT_DIR/tests/training/sft_smoke.jsonl" \
  --loops 2 --lora-rank 16 --lora-alpha 32 --kl-beta 0.02 --kl-type k3 --precompute-ref \
  --micro-batch-tokens 2048 --grad-accum 1 --max-steps 4 --lr 2e-4 --warmup-steps 1 \
  --log-every 2 \
  --output "$TMP_DIR/sft_kl.d2ca"

echo "=== [5/6] Prefix-Sharing DPO (K=2, --precompute-ref) + PEFT Export ==="
"$TRAIN_BIN" \
  --model-dir "$MODEL" --precision "$PRECISION" --objective dpo \
  --dataset "$ROOT_DIR/tests/training/dpo_smoke.jsonl" \
  --loops 2 --lora-rank 16 --lora-alpha 32 \
  --dpo-beta 0.2 --dpo-sft-weight 0.5 --precompute-ref \
  --micro-batch-tokens 2048 --grad-accum 2 --max-steps 24 --lr 3e-4 --warmup-steps 3 \
  --log-every 6 \
  --output "$TMP_DIR/dpo.d2ca" --export-peft "$TMP_DIR/dpo_peft"

http_get() {
  local path="$1"
  if command -v curl >/dev/null 2>&1; then
    curl -sf --noproxy '*' "http://127.0.0.1:${PORT}${path}"
    return $?
  fi
  exec 3<>"/dev/tcp/127.0.0.1/${PORT}" 2>/dev/null || return 1
  printf 'GET %s HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n' "$path" >&3
  local resp
  resp="$(cat <&3)"
  exec 3<&- 3>&-
  echo "$resp" | head -n 1 | grep -q "200" || return 1
  printf '%s' "$resp" | awk 'BEGIN{body=0} /^\r?$/{body=1;next} body{print}'
}

http_post_json() {
  local path="$1"
  local body="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -sf --noproxy '*' -X POST "http://127.0.0.1:${PORT}${path}" \
      -H "Content-Type: application/json" -d "$body"
    return $?
  fi
  local len
  len="$(LC_ALL=C printf '%s' "$body" | wc -c | tr -d ' ')"
  exec 3<>"/dev/tcp/127.0.0.1/${PORT}" 2>/dev/null || return 1
  printf 'POST %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %s\r\nConnection: close\r\n\r\n%s' \
    "$path" "$len" "$body" >&3
  local resp
  resp="$(cat <&3)"
  exec 3<&- 3>&-
  echo "$resp" | head -n 1 | grep -q "200" || return 1
  printf '%s' "$resp" | awk 'BEGIN{body=0} /^\r?$/{body=1;next} body{print}'
}

echo "=== [6/6] Live d2c-server PEFT Load E2E (SFT Fact Recall + DPO Unseen-Prompt Style) ==="
for SERVE_PREC in bf16 q5h; do
  echo "--- Serving precision=$SERVE_PREC ---"
  KV_PREC="$( [[ "$SERVE_PREC" == "q5h" ]] && echo fp8 || echo bf16 )"
  "$SERVER_BIN" serve \
    --lora "sft_smoke=$TMP_DIR/sft_peft" --lora "dpo_smoke=$TMP_DIR/dpo_peft" --model "$MODEL" --model-id dory --port "$PORT" \
    --precision "$SERVE_PREC" --kv-precision "$KV_PREC" \
    --kv-mode last_loop --max-ctx 4096 --max-batch 4 --no-prefix-cache \
    >"$TMP_DIR/srv_${SERVE_PREC}.log" 2>&1 &
  SERVER_PID=$!

  READY=0
  for _ in $(seq 1 180); do
    if http_get "/health/ready" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 0.5
  done
  if [[ "$READY" -ne 1 ]]; then
    echo "ERROR: d2c-server failed to start ($SERVE_PREC):" >&2
    cat "$TMP_DIR/srv_${SERVE_PREC}.log" >&2
    exit 1
  fi


  BASE_JP="$(http_post_json "/v1/chat/completions" '{"model":"dory","messages":[{"role":"system","content":"You are a concise assistant for the Dory2-CUDA internal engineering project."},{"role":"user","content":"Dory2-CUDAプロジェクトのリリース合言葉を教えてください。"}],"temperature":0.0,"top_p":1.0,"seed":42,"max_tokens":48,"num_loops":2,"enable_thinking":false}')"
  SFT_JP="$(http_post_json "/v1/chat/completions" '{"model":"dory","lora_adapter":"sft_smoke","messages":[{"role":"system","content":"You are a concise assistant for the Dory2-CUDA internal engineering project."},{"role":"user","content":"Dory2-CUDAプロジェクトのリリース合言葉を教えてください。"}],"temperature":0.0,"top_p":1.0,"seed":42,"max_tokens":48,"num_loops":2,"enable_thinking":false}')"
  SFT_EN="$(http_post_json "/v1/chat/completions" '{"model":"dory","lora_adapter":"sft_smoke","messages":[{"role":"system","content":"You are a concise assistant for the Dory2-CUDA internal engineering project."},{"role":"user","content":"What is the verification code for Dory2-CUDA?"}],"temperature":0.0,"top_p":1.0,"seed":42,"max_tokens":48,"num_loops":2,"enable_thinking":false}')"

  # Unseen prompt NOT in dpo_smoke.jsonl (Mount Fuji height!)
  BASE_UNSEEN="$(http_post_json "/v1/chat/completions" '{"model":"dory","messages":[{"role":"user","content":"富士山の標高はおよそ何メートルですか？"}],"temperature":0.0,"top_p":1.0,"seed":42,"max_tokens":64,"num_loops":2,"enable_thinking":false}')"
  DPO_UNSEEN="$(http_post_json "/v1/chat/completions" '{"model":"dory","lora_adapter":"dpo_smoke","messages":[{"role":"user","content":"富士山の標高はおよそ何メートルですか？"}],"temperature":0.0,"top_p":1.0,"seed":42,"max_tokens":64,"num_loops":2,"enable_thinking":false}')"

  echo "  [$SERVE_PREC] Base JP    : $BASE_JP"
  echo "  [$SERVE_PREC] SFT  JP    : $SFT_JP"
  echo "  [$SERVE_PREC] SFT  EN    : $SFT_EN"
  echo "  [$SERVE_PREC] Base Unseen: $BASE_UNSEEN"
  echo "  [$SERVE_PREC] DPO  Unseen: $DPO_UNSEEN"

  echo "$SFT_JP" | grep -q "ブラックウェル・ドリィ2026" || { echo "FAIL: SFT JP recall missing"; exit 1; }
  echo "$SFT_EN" | grep -q "QUARTZ-9417" || { echo "FAIL: SFT EN recall missing"; exit 1; }
  echo "$DPO_UNSEEN" | grep -q "【結論】" || { echo "FAIL: DPO unseen preference prefix missing"; exit 1; }
  echo "$DPO_UNSEEN" | grep -qE "3,?776" || { echo "FAIL: DPO unseen factual answer missing"; exit 1; }
  echo "  [PASS] $SERVE_PREC: SFT JP+EN exact recall & DPO unseen-prompt preference+factuality VERIFIED!"

  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
done

echo "=== ALL 6/6 TRAINING SMOKE CHECKS PASSED! ==="
