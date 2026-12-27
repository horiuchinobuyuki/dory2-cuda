# d2c のベンチマーク

[English](BENCHMARKS.md) · [README](README.ja.md)

各推論エンジンは NVIDIA RTX PRO 6000 Blackwell Max-Q（96 GB、300 W）1基上で実行しています（CUDA Toolkit 13.5、ドライバー 595.112.07）。

![d2c の速度と精度ベンチマーク](benchmarks/overview.svg)

## 長文のプレフィルとデコード

**入力 16,384 トークンで Split-K プレフィルを使うと、全区間 `K=4` に比べて TTFT は `K=2→4` で 37%（1,045 → 655 ms）、`K=1→4` で 58%（1,045 → 434 ms）短縮しました。** 末尾256トークンとデコードを K=4 に保つことで、長文100問では `K=2→4` が全区間 `K=4` と同等の精度（F1 55.7%・完全一致 36%、対する `4→4` は F1 55.3%・完全一致 37%）を維持し、`K=1→4` も全区間 `K=1` からの落ち込みの大半を回復しました（F1 52.5%、対する `1→1` は 48.9%）。

重みは Q5H、KV キャッシュは FP8、保持方式は `last_loop` です。先頭 K はプレフィルの末尾256トークンを除く区間に適用します。

| 先頭 K | 末尾・デコード K | TTFT 4K (ms) | 4K (tok/s) | TTFT 16K (ms) | 16K (tok/s) | 完全一致率 | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 95 | 375.8 | 412 | 348.8 | 30% | 48.9% |
| 2 | 2 | 138 | 257.4 | 618 | 237.9 | 36% | 56.2% |
| 3 | 3 | 184 | 196.2 | 830 | 181.4 | 36% | 53.4% |
| 4 | 4 | 232 | 158.5 | 1,045 | 146.3 | 37% | 55.3% |
| 1 | 4 | 115 | 158.3 | 434 | 146.5 | 33% | 52.5% |
| 2 | 4 | 160 | 158.4 | 655 | 146.2 | 36% | 55.7% |

速度測定の入力長は 4,096 と 16,384 トークンです（`--no-prefix-cache` 指定）。正答率には LongBench の HotpotQA と Qasper を各50問（入力 1,908〜17,572 トークン）使用し、貪欲デコード1回で英字の大小・句読点・冠詞・空白を正規化して完全一致率とトークン F1（参照解答の最高点）を求めます。

[速度の実測値](benchmarks/loop-timings.json) · [問題ごとの採点結果](benchmarks/loops.csv)

Split-K プレフィルは単一キャッシュを上書き共有する `last_loop` と組み合わせて使用します（`per_loop` でのキャッシュ一致検証は[下のキャッシュ試験](#split-k-とプレフィックスキャッシュ)、過去の8問補足データは [scores.json](benchmarks/scores.json) を参照）。先頭区間の Attention KV は `先頭 K` 時点の表現で固定されてデコード時に再計算されないため、TTFT 最短は `1→4`、長文全体の多段検索で全区間 `4→4` に近い精度を安定させやすいのは本文 KV も1回反復洗練される `2→4` です（LongBench を200問に拡大した検証では対 `4→4` の貪欲 F1 差が `1→4` で −4.3 pt、`2→4` で −1.8 pt）。対象タスクの実データで `--prefill-loops 1`・`2`・`0` を比較して選択してください。

## K=2 での推論エンジン比較

入力 4,096 トークンの BF16・`per_loop` 比較では、`d2c BF16` が `vLLM BF16` に対して TTFT を 14% 短縮（190 ms 対 222 ms）し、デコードも 26% 速く（147.8 対 117.7 tok/s）、256 トークン完了を 0.48 秒短縮しました。量子化重み＋8ビット `last_loop` KV キャッシュの比較では、`d2c Q5H` が `vLLM NVFP4` 比でデコード **1.96倍**・TTFT **45%短縮**、`llama.cpp Q5_K_M` 比でデコード **1.75倍**・TTFT **4.8倍高速** となり、同一の公式混合チェックポイントを使う `d2c NVFP4` は TTFT **114 ms**・デコード **246.9 tok/s** を記録しました。

| エンジン | 重み | KV キャッシュ | TTFT | デコード | 完了時間 |
| --- | --- | --- | ---: | ---: | ---: |
| d2c | Q5H（既定） | FP8 `last_loop` | 138 ms | **256.4 tok/s** | **1.13 s** |
| d2c | NVFP4 + MXFP8 + BF16 | FP8 `last_loop` | **114 ms** | 246.9 tok/s | 1.15 s |
| d2c | FP8 | FP8 `last_loop` | 143 ms | 215.8 tok/s | 1.33 s |
| d2c | BF16 | BF16 `per_loop` | 190 ms | 147.8 tok/s | 1.91 s |
| vLLM | NVFP4 + MXFP8 + BF16 | FP8 `last_loop` | 251 ms | 130.6 tok/s | 2.20 s |
| vLLM | BF16 | BF16 `per_loop` | 222 ms | 117.7 tok/s | 2.39 s |
| llama.cpp | Q5_K_M | Q8_0 `last_loop` | 667 ms | 146.2 tok/s | 2.41 s |
| llama.cpp | BF16 | BF16 `per_loop` | 702 ms | 104.6 tok/s | 3.14 s |

- すべての行は同一の物理 GPU 上で測定しています。8ビット KV キャッシュは d2c と vLLM が FP8、llama.cpp がブロック量子化の Q8_0 です。
- `per_loop` はループごとに独立した KV キャッシュを持ち、`last_loop` は最終ループの KV だけを保持します。
- 速度はローカルの `/v1/completions` でウォームアップ後に単一リクエストを3回測定した中央値です（色名系列から貪欲デコードで256トークン生成）。TTFT は送信から最初の空でない SSE テキスト受信まで、デコード速度は最初と最後のテキスト受信間隔で255を割った値です。
- 速度測定ではプレフィックス再利用、投機的デコード、Thinking、LoRA を無効にしています。[各構成の測定ログ](benchmarks/serving) · [初期の2基測定ログ](benchmarks/timings.json)

## 日英600問の正答率

各列は `貪欲 / サンプリング`（各問1回 / 各問3回）の順です。Thinking 無効の440問は、JCommonsenseQA（200問）が選択肢一致、GSM8K（120問）が最終数値一致、JSQuAD（120問）が参照解答との完全一致です。

JNLI 160問（含意35、矛盾41、中立84）は Thinking を有効にし、推論過程を含めて出力上限を 4,096 トークンに設定しました。推論過程が別フィールドにある場合は本文、それ以外は最後の `</think>` 以降を採点し、未回答（`<think>` 途中での上限到達など）や A/B/C 以外は不正解とします（JNLI 件数の分母は `160 / 480`）。

| 構成 | 日英600問 | JNLI 以外の440問 | JNLI（Thinking） | JNLI 上限到達 | JNLI 未回答 |
| --- | ---: | ---: | ---: | ---: | ---: |
| d2c Q5H | 72.00% / 71.67% | 78.18% / 77.88% | 55.00% / 54.58% | 44 / 143 | 44 / 143 |
| d2c NVFP4 | 72.50% / 69.83% | 78.86% / 76.14% | 55.00% / 52.50% | 36 / 144 | 36 / 144 |
| d2c FP8 | 72.33% / 70.78% | 78.86% / 76.89% | 54.38% / 53.96% | 44 / 140 | 44 / 140 |
| d2c BF16 | 71.50% / 70.33% | 78.41% / 77.05% | 52.50% / 51.88% | 56 / 177 | 56 / 177 |
| vLLM NVFP4 | 71.33% / 69.33% | 77.27% / 75.53% | 55.00% / 52.29% | 47 / 165 | 47 / 165 |
| vLLM BF16 | 70.17% / 69.00% | 79.32% / 76.21% | 45.00% / 49.17% | 70 / 196 | 69 / 196 |
| llama.cpp Q5_K_M | 73.33% / 69.94% | 79.32% / 76.59% | 56.88% / 51.67% | 43 / 164 | 43 / 164 |
| llama.cpp BF16 | 71.50% / 70.33% | 78.64% / 76.67% | 51.88% / 52.92% | 54 / 162 | 54 / 162 |

[タスク別集計](benchmarks/summary.csv)は `python3 benchmarks/baselines.py` で再生成できます（[d2c.csv](benchmarks/d2c.csv)・[paired.csv](benchmarks/paired.csv)・[quantized.csv](benchmarks/quantized.csv) の非 JNLI 行と [jnli.csv](benchmarks/jnli.csv) を結合）。問題単位の層化ブートストラップによる95%信頼区間は `python3 benchmarks/compare.py`（要 NumPy）で計算できます。

## Thinking モードの数学・指示追従評価

K=2 で各問1回生成し、AIME は整数解、IFBench は公式採点器のプロンプト単位の厳密な指示遵守率で評価します。

| 評価セット | NVIDIA 公表値 | d2c BF16 | d2c Q5H |
| --- | ---: | ---: | ---: |
| AIME 2025 | 91.4% | 22/30 (73.3%) | 25/30 (83.3%) |
| AIME 2026 | 89.6% | 23/30 (76.7%) | 24/30 (80.0%) |
| IFBench | 72.7% | 43/60 (71.7%) | 46/60 (76.7%) |

AIME では60問中、BF16 で13問、Q5H で9問が最終解答の前に出力上限の 32,768 トークンに達し、誤答となりました。デコードが支配的な長時間評価のため、デコードカーネルを変更していない直近のプレフィル高速化後の再計測は省略しています。[NVIDIA (NeMo Gym / Evaluator SDK)](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/main/README.md#benchmarks) · [CSV](benchmarks/thinking.csv)

## 同時リクエスト数とスループット

各推論サーバーを最大32スロット（`K=2`、Thinking・投機的デコード・プレフィックス再利用・LoRA 無効）で起動し、同時リクエスト数 `C` を維持して入力 4,096・出力 256 トークンの貪欲デコードを測定しました。

![総デコードスループットと TTFT P95](benchmarks/scaling.svg)

| C | d2c BF16 | d2c Q5H | vLLM BF16 | vLLM NVFP4 | llama.cpp BF16 | llama.cpp Q5_K_M |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 147.7 | **256.4** | 114.8 | 130.0 | 102.4 | 146.4 |
| 2 | 221.2 | **322.7** | 184.5 | 227.1 | 149.8 | 230.6 |
| 4 | 366.3 | **529.1** | 326.3 | 403.6 | 182.2 | 246.9 |
| 8 | 513.5 | **677.2** | 470.6 | 515.8 | 192.9 | 247.6 |
| 16 | 636.6 | **778.9** | 618.3 | 647.4 | 217.7 | 273.8 |
| 32 | 708.8 | **852.9** | 728.5 | 736.1 | 266.9 | 303.9 |

表の単位は総デコードスループット（`tok/s`、各応答の先頭トークンを除く生成トークン合計を、いずれかのリクエストがデコード中だった時間区間の和集合で割った値）です。プレフィルや待機を含む実時間あたりの総出力 `tok/s` は [serving.csv](benchmarks/serving.csv) に収録しています。

<details>
<summary>TTFT と TPOT の中央値・P95（ミリ秒）</summary>

| 構成 | C | 件数 | TTFT 中央値 | TTFT P95 | TPOT 中央値 | TPOT P95 |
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

各クライアントは応答完了直後に次のリクエストを送信します。TPOT（Time Per Output Token）は最初と最後のテキスト受信間隔を255で割った値です。P95 は nearest-rank 法による値（16件以下の行では最大値）です。

</details>

### Mixed-K 連続バッチと8並列での出力一致

入力 4,096・出力 256 トークンの16件について、単独実行（`C=1`）と8並列（`C=8`）の貪欲デコード出力を照合しました（d2c はトークン ID 列、vLLM と llama.cpp は生成テキストの SHA-256。バッチサイズ変化に伴う浮動小数点丸め差で256ステップ中の近接 argmax が分岐する場合があります）。Mixed-K はリクエストごとに `K=1..4` を巡回指定し、右列はプレフィルを含む実時間出力 `tok/s` です。

| 構成 | K=2 完全一致件数 | Mixed K=1..4 完全一致件数 | Mixed-K 出力 tok/s |
| --- | ---: | ---: | ---: |
| d2c BF16 | 13/16 | 14/16 | 356.9 |
| **d2c Q5H** | 12/16 | 9/16 | **489.8** |
| vLLM BF16 | 13/16 | — | — |
| vLLM NVFP4 | 14/16 | 14/16 | 298.1 |
| llama.cpp BF16 | 16/16 | — | — |
| llama.cpp Q5_K_M | 13/16 | — | — |

vLLM NVFP4 の Mixed-K は上限 `n_recurrent_loops=4` で起動しています（同じプロセスで K=2 固定時は 12/16 一致・488.7 tok/s）。この llama.cpp ビルドはロード時に K を固定します。全並列テストを通じて UTF-8 置換文字（文字化け）は0件でした。

## Split-K とプレフィックスキャッシュ

入力 16,384 トークンのうち先頭 16,128 トークンを K=1、末尾 256 トークンと 256 トークンのデコードを K=4 で実行し、初回（Cold）・末尾256トークンのみ変更した2回目（全体の 98.44% がキャッシュヒット）・同一入力の3回目で `d2c-server` 内部 TTFT の中央値（3組）と `--no-prefix-cache` 実行とのトークン ID 完全一致を検証しました。

| 構成 | 初回 TTFT | 末尾変更 TTFT | 同一入力 TTFT | キャッシュ無効時との一致 |
| --- | ---: | ---: | ---: | ---: |
| d2c BF16（`per_loop`） | 645.1 ms | 56.2 ms（**11.5×**） | 56.9 ms | 9/9 |
| **d2c Q5H（`last_loop`）** | **467.4 ms** | **32.2 ms（14.5×）** | **32.1 ms** | **9/9** |

## 投機的デコード

`Q5H`・FP8 `last_loop`・同時実行数1で、5種類のタスク（コード、JSON、数学、質問応答、転記 × 各3入力、EOS 無視の256トークン貪欲デコード）を測定しました。速度比は非投機実行の合計所要時間を各方式の合計所要時間で割った値です。複数候補の一括検証は1行 GEMV ではなく Tensor Core GEMM を使うため、256ステップ中の僅差のロジット丸めで非投機実行と系列が分岐する場合があります（`完全一致` は256トークン全長が一致した件数）。

| オプション | K | 実時間速度比 | デコード中央値 | 候補トークン受理率 | 256トークン完全一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--loop-draft` | 2 | 1.15× | 283.5 tok/s | 93.2% | 6/15 |
| `--loop-draft` | 4 | **1.47×** | 229.1 tok/s | 90.5% | 6/15 |
| `--loop-draft --adaptive-draft` | 2 | 1.15× | 280.7 tok/s | 88.3% | 6/15 |
| `--loop-draft --adaptive-draft` | 4 | **1.58×** | 243.8 tok/s | 87.5% | 6/15 |
| `--prompt-lookup` | 2 | **1.51×** | 351.6 tok/s | 43.7% | 6/15 |
| `--prompt-lookup` | 4 | 1.43× | 188.4 tok/s | 39.9% | 9/15 |

[タスク別の投機的デコード結果](benchmarks/speculative.csv) · [プレフィックスキャッシュ結果](benchmarks/prefix.csv)

## 再現手順

`d2c` の `bf16` / `q5h` / `fp8` には[公式 BF16 チェックポイント](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be)、`--precision nvfp4` と `vLLM NVFP4` には[公式の混合 NVFP4 チェックポイント](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/tree/f022d0a377748caa0442ee6b008d2b7f1113a7d2)を使用します。

```sh
# 長文ループ速度測定（先頭 K=1・末尾/デコード K=4。固定 K では --prefill-loops 0）
./build/d2c-server serve "$MODEL" --ctx 49152 --max-batch 8 --no-prefix-cache \
  --precision q5h --kv-precision fp8 --kv-mode last_loop --prefill-loops 1 --prefill-tail-tokens 256
python3 tests/speed.py d2c 4 8080 4096
python3 tests/speed.py d2c 4 8080 16384
```

[LongBench](https://github.com/THUDM/LongBench) のチェックアウトを `LongBench/` に置き、[固定リビジョン](tests/prompts.json)の [data.zip](https://huggingface.co/datasets/THUDM/LongBench) と同じ階層から `python3 /path/to/tests/loop_quality.py 14`（`d2c-server --prefill-loops` に合わせて `11`, `22`, `33`, `44`, `14`, `24`）を実行します。

<details>
<summary>d2c の並列・プレフィックスキャッシュ・投機的デコード・正答率測定コマンド</summary>

各コメント欄の起動オプションに合わせて `d2c-server` を再起動して実行します。

```sh
# 単発 K=2 速度と Thinking 無効 440問 (--ctx 8192 --max-batch 8 --no-prefix-cache)
python3 tests/speed.py d2c 2 8080
(cd "$DATA" && python3 "$OLDPWD/tests/accuracy.py" d2c --non-jnli)

# Thinking 有効 JNLI 160問 (--ctx 4608 --max-batch 128 --no-prefix-cache)
(cd "$DATA" && python3 "$OLDPWD/tests/accuracy.py" d2c --jnli-thinking)

# 並列スケーリングと C=8 一致検証 (--ctx 8192 --max-batch 32 --no-prefix-cache)
python3 tests/concurrency.py d2c
python3 tests/parity.py d2c
python3 tests/parity.py d2c --mixed

# Split-K プレフィックスキャッシュ (--ctx 32768 --max-batch 8, --no-prefix-cache あり/なし)
python3 tests/features.py prefix

# 投機的デコード (--ctx 8192 --max-batch 8 --no-prefix-cache, Q5H;
# 無印 / --loop-draft / --loop-draft --adaptive-draft / --prompt-lookup で各回実行)
python3 tests/features.py spec
python3 benchmarks/features.py
```

</details>

<details>
<summary>vLLM と llama.cpp（BF16 / 量子化）のビルドと測定コマンド</summary>

llama.cpp は [CUDA 対応コミット](https://github.com/shan18/llama.cpp/commit/957aeb2e512bf105175ef5992d61d4e1842c9755)と [公式 BF16 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9) を使用し、量子化版は `llama-quantize "$BF16_GGUF" q5.gguf Q5_K_M 6`（実測 5.88 bits/weight）で生成します。vLLM は `vllm/vllm-openai:v0.34.0` に [PR #69214](https://github.com/vllm-project/vllm/pull/69214)（`46aa641`）をバックポートした環境で、`searched-3p5gb` の NVFP4 / MXFP8 行列を Marlin で実行します（BF16 チェックポイントへの `--quantization fp8` はローダー側で拒否されます）。

推論サーバーは1プロセスずつ起動します（`tests/baseline-server.sh` で `bf16` / `quantized` とスロット数 `8` / `32` / `128` を切り替えられます）。

```sh
export GGUF="$PWD/q5.gguf"
export MODEL="$NVFP4_DIR"
export ENGINE=vllm  # vllm | llama

tests/baseline-server.sh "$ENGINE" quantized 8
python3 tests/speed.py "$ENGINE" 2 8080
(cd "$DATA" && python3 "$OLDPWD/tests/accuracy.py" "$ENGINE" --non-jnli)

# 32スロットで並列性能、128スロットで Thinking 有効 JNLI を測定
tests/baseline-server.sh "$ENGINE" quantized 32
python3 tests/concurrency.py "$ENGINE" > run.jsonl
python3 tests/parity.py "$ENGINE" > parity.jsonl

tests/baseline-server.sh "$ENGINE" quantized 128
(cd "$DATA" && python3 "$OLDPWD/tests/accuracy.py" "$ENGINE" --jnli-thinking)

# vLLM の Mixed-K 測定 (LOOPS=4 tests/baseline-server.sh vllm quantized 32)
python3 tests/mixed.py > mixed.jsonl
python3 benchmarks/check_outputs.py
```

</details>

<details>
<summary>日英600問と Thinking 評価のデータセット配置</summary>

- PyArrow をインストールし、データディレクトリに [JGLUE](https://github.com/yahoojapan/JGLUE/tree/6f071c09316baae89c3d083a90985b4b1cb9968c)（v1.3 検証セット）を `JGLUE/` として、[GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main)（`main` テストセット）の `test-00000-of-00001.parquet` を直下に配置します。
- Thinking 評価（AIME / IFBench）には [AIME 2025](https://huggingface.co/datasets/math-ai/aime25/tree/563bb8404243c5f09de6ec262f2db674fe5bce9b) の `test.jsonl`、[AIME 2026](https://huggingface.co/datasets/math-ai/aime26/tree/79037aebdb6580008fb960d17cb21fd3099083e3) の `aime2026.jsonl`、[IFBench](https://github.com/allenai/IFBench/tree/36e538d6c7fd293a810c662db36f2e359f87855d) のチェックアウト（`IFBench/`）と依存パッケージ、および NLTK の `punkt`、`punkt_tab`、`stopwords`、`averaged_perceptron_tagger_eng`（`nltk_data/`）を配置します。
- AIME / IFBench 用の `d2c-server` は `--ctx 34816 --max-batch 32 --max-loops 2 --no-prefix-cache` で起動します（`bf16` は `--precision bf16 --kv-precision bf16 --kv-mode per_loop`、`q5h` は既定精度。[recheck.csv](benchmarks/recheck.csv) は `--ctx 67584 --max-batch 16` と `--aime-64k`）。
- LongBench と Thinking 無効の評価は最大8並列、出力上限は JSQuAD が256、それ以外が 4,096 トークンです。サンプリングは Thinking を含め temperature=1、top_p=0.95、top_k=0、反復ペナルティなしです。

```sh
python3 /path/to/tests/accuracy.py d2c --verify-only
python3 /path/to/tests/accuracy.py d2c --thinking bf16 --verify-only
```

</details>

コミット済みの測定ログから `python3 benchmarks/baselines.py`、`python3 benchmarks/serving.py`、`python3 benchmarks/compare.py`、`python3 benchmarks/plot.py`、`python3 benchmarks/scaling.py` で集計 CSV と SVG グラフをすべて再生成できます。
