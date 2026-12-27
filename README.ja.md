# d2c · Dory 2.0 on NVIDIA CUDA

[English](README.md) · [ベンチマーク](BENCHMARKS.ja.md) · [AMD Strix Halo 版 (d2s)](https://github.com/horiuchinobuyuki/dory2-strix-halo/blob/main/README.ja.md)

**d2c** は [NVIDIA Nemotron Labs Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) 向けの C++20/CUDA 推論・LoRA 学習エンジンです。`d2c-server` は CLI 生成と Continuous Batching 対応の OpenAI 互換 HTTP API を提供し、`d2c-train` は LoRA アダプターの学習（SFT / DPO）を行います。どちらも実行時に Python ランタイムを必要としません。

Dory 2.0 はモデル中央の共有ブロックをトークンごとに K 回（`K=1..4`）反復適用します。d2c は既定でロード時にアダマール変換付きの5ビット重み量子化（`Q5H`、スケール込み 5.25 bit/weight）と FP8・`last_loop` KV キャッシュを使用します。

![d2c の速度と精度ベンチマーク](benchmarks/overview.svg)

- **単発・高並列の推論速度**（RTX PRO 6000 Blackwell Max-Q）: K=2 の既定構成（`d2c Q5H`）で **256.4 tok/s・TTFT 138 ms**（`vLLM NVFP4` 比でデコード **1.96倍**・TTFT **45%短縮**、`llama.cpp Q5_K_M` 比でデコード **1.75倍**・TTFT **4.8倍高速**、ピーク VRAM **7.6 GiB**。BF16 同士でも `d2c BF16` が TTFT・デコードの両方で `vLLM BF16` を上回ります）。Continuous Batching により32並列で総デコード **852.9 tok/s**（`K=1..4` 混在の8並列でも **489.8 tok/s**）まで伸び、16K 長文では Split-K（`K=1→4` / `K=2→4`）で **TTFT を 37〜58% 短縮**、自己投機的デコード（`--loop-draft --adaptive-draft`）で K=4 を **1.58倍** 加速します。
- **8構成での精度検証と実装の健全性**: 日英600問（JNLI 160問は Thinking 有効）において、`d2c` の全精度（`BF16`, `Q5H`, `FP8`, `NVFP4`）が vLLM・llama.cpp と整合する正答率（貪欲 **71.50〜72.50%**、サンプリング **69.83〜71.67%**）を示し、Thinking `IFBench` も NVIDIA 公表値 `72.7%` に対し `71.7%`（BF16）/ `76.7%`（Q5H）と整合しています。

## K=2 での推論性能

RTX PRO 6000 Blackwell Max-Q 1基で、入力 4,096・出力 256 トークンの単一リクエストを3回測定した中央値です（完了時間の短い順）。BF16 構成は BF16 `per_loop` KV キャッシュ、量子化構成は8ビット `last_loop` KV キャッシュを使用しています。

| エンジンと重み | KV キャッシュ | TTFT | デコード | 完了時間 | 日英600問（貪欲 / サンプリング） |
| --- | --- | ---: | ---: | ---: | ---: |
| d2c Q5H（既定） | FP8 `last_loop` | 138 ms | **256.4 tok/s** | **1.13 s** | 72.00% / **71.67%** |
| d2c NVFP4¹ | FP8 `last_loop` | **114 ms** | 246.9 tok/s | 1.15 s | 72.50% / 69.83% |
| d2c FP8 | FP8 `last_loop` | 143 ms | 215.8 tok/s | 1.33 s | 72.33% / 70.78% |
| d2c BF16 | BF16 `per_loop` | 190 ms | 147.8 tok/s | 1.91 s | 71.50% / 70.33% |
| vLLM NVFP4¹ | FP8 `last_loop` | 251 ms | 130.6 tok/s | 2.20 s | 71.33% / 69.33% |
| vLLM BF16 | BF16 `per_loop` | 222 ms | 117.7 tok/s | 2.39 s | 70.17% / 69.00% |
| llama.cpp Q5_K_M | Q8_0 `last_loop` | 667 ms | 146.2 tok/s | 2.41 s | **73.33%** / 69.94% |
| llama.cpp BF16 | BF16 `per_loop` | 702 ms | 104.6 tok/s | 3.14 s | 71.50% / 70.33% |

¹ NVIDIA 公式の混合量子化チェックポイント（`searched-3p5gb`: NVFP4、MXFP8、BF16）です。日英600問のうち JNLI 160問のみ Thinking を有効にしています。[並列スケーリング・投機的デコード・プレフィックスキャッシュ・測定条件の詳細](BENCHMARKS.ja.md)

## 長文のプレフィル設定（Split-K）

**長文を K=4 で生成する場合、応答速度重視の `--prefill-loops 1`（`K=1→4`）または多段検索の精度重視の `--prefill-loops 2`（`K=2→4`）に `--prefill-tail-tokens 256` を組み合わせます。** 重みと KV キャッシュには既定の Q5H と FP8（`last_loop`）を使います。

16,384 トークン入力での[ループ設定6通りの比較](BENCHMARKS.ja.md#長文のプレフィルとデコード)では、全区間 `K=4`（1,045 ms・F1 55.3%・完全一致 37%）に対し、`K=1→4` は **TTFT 58%減（434 ms・F1 52.5%・完全一致 33%）**、`K=2→4` は **TTFT 37%減（655 ms・F1 55.7%・完全一致 36%）** でデコード速度（約146 tok/s）を維持しました。プレフィックスキャッシュ有効時は、`K=1→4` の 16K TTFT が初回 **467 ms** から共通先頭区間のヒット時に **32 ms**（**14.5倍**）まで短縮します（[詳細](BENCHMARKS.ja.md#split-k-とプレフィックスキャッシュ)）。

Split-K（`last_loop`）では末尾256トークンとデコードは K=4 で実行されますが、それより前の本文区間の Attention KV キャッシュは `--prefill-loops` 時点の表現で固定され、後から再計算されません。`--prefill-loops 1` は本文を1周のみ（反復洗練なし）で処理するため TTFT が最短になる一方、長文全体の根拠を突き合わせる多段検索では `--prefill-loops 2`（本文 KV も1回反復洗練）の方が全区間 K=4 に近い検索精度を安定して維持できます（LongBench を200問に拡大した検証では、全区間 K=4 との貪欲 F1 差が `1→4` で −4.3 pt、`2→4` で −1.8 pt）。タスクやプロンプト特性によって感度が変わるため、実運用では手元のデータで `--prefill-loops 1`・`2`・`0`（全区間同一 K）を比較して選ぶことを推奨します。

[ビルド](#ビルド)と[モデルの取得](#cli)を済ませたら、以下の設定で `d2c-server` を起動し、**API リクエストに `"num_loops": 4` を指定してください**（省略時は K=2）。

```sh
# TTFT 最優先なら --prefill-loops 1、多段検索の精度重視なら --prefill-loops 2
./build/d2c-server serve "$MODEL" --ctx 49152 --max-batch 8 \
  --precision q5h --kv-precision fp8 --kv-mode last_loop \
  --prefill-loops 1 --prefill-tail-tokens 256
```

入力が256トークン以下なら全区間が K=4 になります。末尾256トークンより前の共通部分はプレフィックスキャッシュで自動的に再利用されます。

## ビルド

Linux x86-64、CUDA Toolkit 12.8 以降（検証環境は 13.5）、C++20 コンパイラ、CMake 3.24 以上、Ninja を使用します。以下は Blackwell（`120a`）向けです。Ada では `89`、両対応にする場合は `"89;120a"` を指定してください。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DD2C_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

## CLI

Hugging Face CLI で BF16 チェックポイントを取得します。手元にある場合は `MODEL` にそのディレクトリを指定してください。

```sh
export MODEL="$HOME/models/dory2-bf16"
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --local-dir "$MODEL"
./build/d2c-server generate "$MODEL" --prompt '日本の首都を一言で教えてください。' --max-tokens 32
```

## OpenAI 互換 API

> **実験用です。インターネットには公開しないでください。** この推論サーバーは `127.0.0.1` のみで待ち受け、認証と TLS はありません。ポート転送やトンネル経由の公開も避けてください。

```sh
./build/d2c-server serve "$MODEL"
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16","messages":[{"role":"user","content":"日本の首都は？"}],"num_loops":4,"max_tokens":32}'
```

チャットではリクエストごとに `num_loops`（1〜4、連続バッチ内での混在可）、`enable_thinking`、`lora_adapter`、`stream`（SSE ストリーミング）を指定できます。`GET /v1/models`、`POST /v1/completions`、`GET /health` にも対応し、`Origin` ヘッダー付きのリクエストは拒否します。

## LoRA によるファインチューニング

> **実験段階の機能です。** `d2c-train` は現時点で短時間のスモーク実行（`tests/training/smoke.sh`）による動作確認のみを行っており、本格的な学習検証は未完了です。実用前に損失の推移と未学習サンプルでの出力を確認してください。

`d2c-train` はベースモデルを固定して LoRA アダプターを学習（SFT / DPO）し、`d2c-server --lora NAME=DIR` でそのまま読み込める Hugging Face PEFT 形式で出力します。以下は K=2 と [JSONL サンプル](tests/training)を使う実行例です。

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

量子化ベースモデル（QLoRA）で学習する場合は BF16 チェックポイントに `--precision q5h`、または公式 NVFP4 チェックポイントに `--precision nvfp4` を指定します。推論時はリクエスト JSON に `"lora_adapter": "sft"` または `"dpo"` を指定します（機能テスト: `MODEL="$MODEL" bash tests/training/smoke.sh`）。

## 主要オプション

| オプション | 既定値 | 用途 |
| --- | --- | --- |
| `--precision` | `q5h` | 重み形式 (`q5h`, `q5h_hq`, `fp8`, `nvfp4`, `bf16`) |
| `--kv-precision` | `fp8` | KV キャッシュのデータ型 (`fp8`, `bf16`, `q4h`) |
| `--kv-mode` | `last_loop` | 最終ループのみ保持。`per_loop` は各ループで独立に保持 |
| `--ctx` | `16384` | 入力と出力を合わせた最大トークン数 |
| `--max-batch` | `8` | 同時処理数の上限（`serve`）。`generate` は1に固定 |
| `--loops` | `2` | `generate` のループ回数（1〜4） |
| `--max-loops` | `4` | ループ回数の上限 |
| `--loop-draft` | 無効 | K=1 をドラフトに使う自己投機的デコード（`--adaptive-draft` で候補長を動的調整） |
| `--prompt-lookup` | 無効 | 入力中の N-gram を参照する投機的デコード |

RTX PRO 6000 Blackwell Max-Q で `--ctx 16384 --max-batch 8` を指定した場合、起動から単一リクエストの推論までに観測したピーク VRAM 使用量は、既定構成で **7.6 GiB**、BF16（重み・KV キャッシュともに BF16、`per_loop`）で **17.4 GiB** です。

## 動作確認

GPU が空いている状態で実行してください。各スクリプトは検証用の `d2c-server` プロセスを一時起動します。速度測定には Python 3、HTTP テストには curl を使います。

```sh
tests/bench-local.sh "$MODEL"
tests/smoke-http.sh "$MODEL"
```

## ライセンス

コードは [MIT License](LICENSE) です。モデルの重みは NVIDIA が定めるライセンス条件に従って別途配布されています。
