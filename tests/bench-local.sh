#!/usr/bin/env bash
set -euo pipefail
model=${1:?Usage: tests/bench-local.sh MODEL_DIR}
port=${PORT:-38081}
server=${SERVER:-./build/d2c-server}
pid=
stop_server() {
    if [[ -n "$pid" ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" || true
        pid=
    fi
}
trap stop_server EXIT
measure() {
    local weights=$1 kv=$2 mode=$3
    shift 3
    echo "$weights weights, $kv cache, $mode"
    "$server" serve "$model" --port "$port" --ctx 8192 --max-batch 8 \
        --precision "$weights" --kv-precision "$kv" --kv-mode "$mode" --no-prefix-cache &
    pid=$!
    for ((i=0; i<120; ++i)); do
        kill -0 "$pid"
        if curl --noproxy '*' -fs "http://127.0.0.1:$port/v1/models" >/dev/null; then break; fi
        sleep 1
    done
    kill -0 "$pid"
    for k in "$@"; do
        python3 tests/speed.py d2c "$k" "$port"
    done
    stop_server
}
if curl --noproxy '*' -s "http://127.0.0.1:$port/" >/dev/null; then
    echo "Port $port is in use" >&2
    exit 1
fi
for w in bf16 fp8 q5h; do measure "$w" bf16 per_loop 2; done
measure q5h fp8 last_loop 2 1 3 4
