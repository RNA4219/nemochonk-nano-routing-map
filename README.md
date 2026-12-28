# Mistral 5 — NemoChonk Nano (95B-A7B MXFP4) Expert Routing Map

**Mistral 公式 MXFP4 原版チェックポイント (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)** に対する、**544,736 実観測トークン（総ルーティング 152,526,080 回）** の多ドメイン MoE Expert ルーティング実測地図・再現スクリプト・集計キット一式です。

- **対象モデル**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`revision: 9cd610c3f4de49ebdaed5ca745acee74757713d6`, 公式 MXFP4 原版・全 4 シャード + `tekken.json` SHA256 検証済み)
- **アーキテクチャ実測構成**: 全 40 デコーダブロック中 **28 MoE 層** × **512 routed experts**（`top-10`, score-space load-balancing bias, `routed_scale = 3.16`, `latent_dim = 768`, `expert_hidden_dim = 4096`）
  - 実 MoE ブロック ID (`layer_ids`, vLLM `MistralLarge5Model` 物理層番号順):
    `[3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37]`
  - Dense 層 (`0, 1, 38, 39`)・FFN なし GDP 専用層 (`2, 6, 11, 16, 21, 26, 31, 35`)・shared expert・MTP (`mtp_layers.*`) は厳密に除外済み。全層とチェックポイント副層番号 (`layers.5..66`) の対応は [`metadata/layer_id_mapping.json`](metadata/layer_id_mapping.json) を参照。
- **計測環境**: NVIDIA DGX Spark (GB10 / SM121 / 128 GB Unified Memory) 上で、`mistral/Mistral5-NemoChonk-Preview` (`16916ca8`) の実装（Wide Residual 3-stream / 3-Householder GDP + FLA Triton / NoPE Sparse MQA / Latent Shortcut MoE + Triton MXFP4 E8M0 デクォント）を忠実再現した [`ml5_capture.py`](ml5_capture.py) により、54.05 GiB 全載せで計測（GPU 単体テスト 7/7 および英語数学・日本語の実生成サニティ検証通過）。
- **集計ツール**: 同梱キット [`route_map.py`](route_map.py) により、各トレースの全不変条件（ID 範囲 `0–511`、top-10 重複なし、`sum == tokens × 10`、prefill/decode 分離）を検証したうえで集計。

---

## 主な実測結果

### 1. 計測規模とコーパス内訳（総トークン数 `544,736` / 総ルーティング `152,526,080` 回）

| フェーズ / ドメイン | 観測トークン数 | 構成比 | 備考 |
| --- | ---: | ---: | --- |
| **Prefill 合計** | **536,576** | 98.50% | 262 chunks × 2,048 tok（Dev 90%: `485,376` / Holdout 10%: `51,200`） |
| **Decode 合計** | **8,160** | 1.50% | 32 プロンプト実自己回帰生成（`temperature=1.0, top_p=1.0, min_p=0.005`） |
| ├ `code` | 169,976 | 31.20% | Apache-2.0 / MIT OSS コード（Python / C++ / CUDA / Rust 等） |
| ├ `ja` | 149,496 | 27.44% | `wikimedia/wikipedia` (`20231101.ja`) + 日本語 decode |
| ├ `en_math` | 129,016 | 23.68% | `wikimedia/wikipedia` (`20231101.en`) + `openai/gsm8k` + 数学 decode |
| ├ `tools_reasoning` | 71,672 | 13.16% | `glaiveai/glaive-function-calling-v2` (400件) + `gsm8k` Mistral v15 `[THINK]` 形式 |
| └ `zh_multi` | 24,576 | 4.51% | `wikimedia/wikipedia` (`zh` / `fr` / `de`) |

> 配布物には入力本文・生成本文・鍵を一切含めず、トークナイズ済みチャンクの SHA256 と出典メタデータのみを [`metadata/corpus_manifest.json`](metadata/corpus_manifest.json) に記録しています。

### 2. 低頻度・未観測エキスパート（全 14,336 枠 = 28 層 × 512 枠）

- **完全 0 ヒット（未観測）**: **19 枠**（全体の 0.133%）
  - `L5`: `[83, 167, 213]`, `L8`: `[160]`, `L9`: `[7, 55, 209]`, `L10`: `[251]`, `L12`: `[136, 201]`, `L15`: `[354]`, `L17`: `[107, 391, 480]`, `L18`: `[176, 485]`, `L20`: `[174]`, `L23`: `[268]`, `L25`: `[429]`
- **1–99 ヒット（< 0.002%）**: **76 枠**（全体の 0.530%）
- **各層下位 K 枠の合計ルーティングシェア（全体 544K トークン）**:
  - 下位 `32 / 512` (6.25%): **0.455%**
  - 下位 `64 / 512` (12.50%): **1.520%**
  - 下位 `96 / 512` (18.75%): **3.103%**
  - 下位 `128 / 512` (25.00%): **5.212%**
  - 下位 `192 / 512` (37.50%): **10.939%**

> **注意**: 0 ヒットは「本コーパスで未観測」であることを示すものであり、モデル全体として永久に不要な Expert であることの証明ではありません。実運用での剪定・オフロード配置は必ず対象ランタイムでの PPL/KL・遅延実測と組み合わせて判断してください。

### 3. Held-out ルーティングカバー率と MXFP4 VRAM 予算見積もり

Dev 90%（485,376 prefill トークン）の **ドメイン均等スコア** のみで上位 K 枠を選定し、未見の **Holdout 10%（51,200 トークン）** および **実 Decode（8,160 トークン）** に対するカバー率を検証した結果です（1 routed expert = `3,342,336 B = 3.1875 MiB/層`、全 512 枠 × 28 層 = `44.62 GiB`）：

| 保持枠 (`K/512`) | MXFP4 Routed 容量 | 削減 VRAM | Holdout 全体 | `ja` | `code` | `en_math` | `tools_reasoning` | `zh_multi` | **Decode 実測** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **480 / 512** (93.75%) | 41.84 GiB | -2.79 GiB | **99.48%** | 99.68% | 99.46% | 99.51% | 99.58% | 97.93% | **97.20%** |
| **448 / 512** (87.50%) | 39.05 GiB | -5.58 GiB | **98.31%** | 98.99% | 98.03% | 98.37% | 98.57% | 94.54% | **94.10%** |
| **416 / 512** (81.25%) | 36.26 GiB | -8.37 GiB | **96.52%** | 97.83% | 95.76% | 96.48% | 96.91% | 92.37% | **90.02%** |
| **384 / 512** (75.00%) | 33.47 GiB | -11.16 GiB | **94.05%** | 96.23% | 92.64% | 93.85% | 94.63% | 89.53% | **85.47%** |
| **320 / 512** (62.50%) | 27.89 GiB | -16.73 GiB | **87.39%** | 92.17% | 84.27% | 86.66% | 87.92% | 81.70% | **75.17%** |
| **256 / 512** (50.00%) | 22.31 GiB | -22.31 GiB | **78.55%** | 86.79% | 73.14% | 77.02% | 78.93% | 72.20% | **63.31%** |

### 4. 本計測で明らかになった 2 つの構造的特徴

1. **層深度による強い偏り（Gini 係数が浅層 0.26 → 深層 0.63 へ急増）**:
   - 浅層 MoE (`L3–L8`) は比較的均一にルーティングされます（`Gini = 0.263–0.322`、上位 384/512 のカバー率 `87.7%–90.2%`）。
   - 深層 MoE (`L22–L37`) は極めて強く特化します（`Gini = 0.566–0.626`、上位 384/512 で **`96.4%–97.8%`**、上位 448/512 で **`99.3%–99.6%`** をカバー）。
   - したがって VRAM 制約下での静的ピン留めや剪定では、全層一律の `K` ではなく **浅層に厚く・深層を絞る層別配分** が大幅に有利になります。
2. **Prefill と Decode の分布シフト（全層平均 Pearson `r = 0.394`）**:
   - 特に中間層 (`L15–L25`) で Prefill と Decode の相関が低下（`L20` で最小 `r = 0.049`）し、Prefill のみで順位付けした `keep_448` は Holdout Prefill で `98.31%` を維持する一方、実 Decode（`[THINK]` 推論含む）では `94.10%` へ低下します。
   - **Prefill 集計のみで Decode 時の配置・剪定を断定せず、Decode 実測を分離評価すべき**ことがデータ上裏付けられました。
3. **層別ドメイン局在（[`analysis/DOMAIN_LOCALIZATION_JA.md`](analysis/DOMAIN_LOCALIZATION_JA.md) / [`analysis/DOMAIN_LOCALIZATION.md`](analysis/DOMAIN_LOCALIZATION.md)）**:
   - ドメイン間トークン数差を均等正規化した全 28 層解析により、**層深度軸 (`L03 → L37`) に明確な 4 段階の棲み分け**（浅層 `L03–L08` 共通汎用 231–377 枠 → 前中層 `L09–L15` で `code` が早期独立し 73–80% を占有 → 後中層 `L17–L25` で CJK 共有プールと `L22` の `code`/`tools` ピーク → 深層 `L27–L37` で CJK 共有が解消し **`ja` はわずか 14–19 枠で 72.5–85.1%・上位 5 枠だけで 45–48% を処理**、`en_math` も `L34–L37` で 56–60% へ急増）を確認。
   - 一方、**層内の Expert ID 番地 (`0..511`) にはクラスタリングなし**（8 区画 $\chi^2 = 2.08\text{–}11.70$, ラグ 1 自己相関 $|r| \le 0.0135$）。
   - さらに **`full_attention` MoE 層は 8/8 層すべてで隣接 `linear_attention` 層よりドメイン分離度（JSD）が高い**（平均 `+0.097 bits`、最大 `L22` `+0.236 bits`）というアーキテクチャ特性を発見しました。

![Layer-by-Layer Domain Localization Heatmap](analysis/domain_localization_heatmap.svg)

---

## 剪定（Pruning）実証検証：Prefill+Decode 合成・層別マップ＆Held-out KL 実測

上記 2 点の知見を受け、完全にリークゼロの検証プロトコル（[`eval_pruning_kl.py`](eval_pruning_kl.py)）で **実物理剪定等価の Held-out KL / Top-1 / Top-5 / Mean NLL 実測** を実施しました。

- **順位付けデータ（Dev のみ）**: `prefill_dev` (`485,376` tok) ＋ 追加バッチ採取した新規 64 プロンプトの `decode_dev` (`16,320` tok, 4 ドメイン均等) を `0.5 : 0.5` で合成。
- **評価データ（完全未見 Holdout）**:
  - ルーティングカバー率: `prefill_holdout` (`51,200` tok) および元 32 プロンプトの `decode_holdout` (`8,160` tok)
  - 厳密 KL / NLL 実測: 全 5 ドメイン未見 9 チャンク（**18,423 位置**、全 262,144 語彙 FP32 ロジット、対 `baseline 512/512` MXFP4 原版）
- **物理剪定セマンティクス**: 各層で除外されたエキスパートのルータースコアを top-10 選択前に `-inf` マスクし、残存エキスパートのみで top-10 を選んで重みを `routed_scale = 3.16` へ再正規化（チェックポイントから該当エキスパートを物理削除したモデルと bit-exact 等価）。

### 検証結果サマリ（自然 4 ドメイン `ja/code/en_math/zh_multi` 14,329 位置 ＋ 全 5 ドメイン 18,423 位置）

| 構成 (`analysis/hybrid_maps/`) | 削減 VRAM | 層別枠範囲 | Holdout Prefill | **Holdout Decode** | **自然4ドメイン KL** | **自然4ドメイン Top-1** | `ja` KL | `code` KL | `en_math` KL | `zh_multi` KL | 全5ドメイン KL / Top-1 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `baseline_512`（無剪定原版） | 0.00 GiB | 512 | 100.00% | 100.00% | `0.0000` | `100.00%` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` / 100.0% |
| **`keep_480_hybrid_layerwise`** | **-2.79 GiB** | `458..511` | **99.47%** | **99.62%** | **`0.0225`** | **`94.96%`** | 0.0196 | 0.0255 | 0.0239 | 0.0195 | `0.1736` / 91.83% |
| `keep_480_hybrid_uniform` | -2.79 GiB | 480 | 99.29% | 99.49% | `0.0238` | `94.94%` | 0.0217 | 0.0244 | 0.0267 | 0.0207 | `0.1951` / 91.83% |
| **`keep_448_hybrid_layerwise`** ★ | **-5.58 GiB** | `404..503` | **97.92%** | **98.64%** | **`0.0298`** | **`94.28%`** | 0.0260 | 0.0353 | 0.0276 | 0.0306 | `0.2007` / 91.20% |
| `keep_448_hybrid_uniform` | -5.58 GiB | 448 | 97.54% | 98.37% | `0.0355` | `93.63%` | 0.0313 | 0.0401 | 0.0339 | 0.0385 | `0.2250` / 90.53% |
| `keep_448_prefill_only_uniform`（対照） | -5.58 GiB | 448 | 98.31% | *94.10%* | `0.0363` | `93.52%` | 0.0263 | 0.0337 | 0.0334 | 0.0673 | `0.2039` / 90.58% |
| **`keep_416_hybrid_layerwise`** | **-8.37 GiB** | `365..495` | **95.31%** | **97.14%** | **`0.0481`** | **`92.89%`** | 0.0411 | 0.0529 | 0.0384 | 0.0721 | `0.2198` / 89.73% |
| `keep_416_hybrid_uniform` | -8.37 GiB | 416 | 94.91% | 96.80% | `0.0497` | `92.24%` | 0.0428 | 0.0600 | 0.0402 | 0.0621 | `0.2512` / 89.01% |
| **`keep_384_hybrid_layerwise`** | **-11.16 GiB** | `327..481` | **91.69%** | **95.18%** | **`0.0811`** | **`90.84%`** | 0.0675 | 0.0908 | 0.0620 | 0.1269 | `0.2762` / 87.82% |
| `keep_384_hybrid_uniform` | -11.16 GiB | 384 | 91.36% | 94.80% | `0.0799` | `90.79%` | 0.0659 | 0.0845 | 0.0594 | 0.1402 | `0.3077` / 87.39% |

> **自然 4 ドメインと全 5 ドメインの差についての透明な注記**:
> `tools_reasoning` チャンクは `glaive-function-calling-v2` へ v15 特殊トークン（`[AVAILABLE_TOOLS]`/`[CALL_ID]`/`[ARGS]`）を簡易連結したテンプレート形式のため、無剪定原版でも `NLL = 4.005`（自然 4 ドメインの `0.844–1.953` に対し高エントロピーな OOD 領域）となり、`tools_reasoning` 単独の KL が `0.70–1.10` と全体平均を強く押し上げています。一方、通常の自然言語・コード・数学・多言語（14,329 位置）では **`keep_448_hybrid_layerwise` (`-5.58 GiB`) で KL `0.0298` / Top-1 `94.28%` / ΔNLL `+0.0024`**、**25% 剪定の `keep_384_hybrid_layerwise` (`-11.16 GiB`) でも KL `0.0811` / Top-1 `90.84%` / Decode カバー `95.18%`** と非常に高い忠実度を維持しています。また `decode_dev` 合成＋層別配分により、同容量の Prefill-only 一律剪定（`keep_448_prefill_only_uniform`）と比較して **未見 Decode カバー率が `+4.54 pt`（`94.10% → 98.64%`）、`zh_multi` KL が半減（`0.0673 → 0.0306`）** しました。詳細は [`analysis/pruning_kl_report.json`](analysis/pruning_kl_report.json) を参照してください。

---

## 一晩単一走査・複合 Expert 剪定パイプライン（`overnight.py`）

DGX Spark 1 台（GB10 / 128 GB Unified Memory）に公式 MXFP4 原版を 1 回ロードし、**Dev 全 501,696 位置（Prefill Dev 237×2,048 = 485,376 ＋ Decode Dev 64×255 = 16,320）の単一走査**で複数剪定指標を同時集計し、翌朝に**モデル再ロードなし・CPU のみ**で候補マップ・差分・保護理由・検証レポートを再生成できるパイプラインです。

### 収集指標と手法の明示的区別
- **頻度・重み（現行互換）**: `hits`, `Σg`, `Σg²`, `positions`（`route_map.py` 互換サマリ同時出力）
- **寄与ノルム（REAP 系）**: 重み適用済み出力 $y_i = g_i f_i$ の `Σ‖y‖₂`, `Σ‖y‖₂²`
- **二次相互作用（HOPE 系, `signed_gram_no_renorm_proxy`）**: 符号付き内積行列 `Σ〈y_i, y_j〉` と共起回数行列 `cooccur`（繰り上げ・再正規化を含まない逐次リスク `F_ii + 2Σ_{j∈D} F_ij` 近似と明記）
- **単一削除代替性（RAZOR 系, `latent_proxy`）**: 原版 top-10 を変えずに次点 $r \notin S$ を観測専用で取得し、768 次元 `routed_accum` 空間での 10 通り繰り上げ誤差 `‖m'_i − m‖₂²` と有効観測数を集計（小標本で RMSNorm + `routed_expert_up_proj` 後の 3072 次元誤差とも較正）
- **同時選択集合（`cooccurrence_9subset_heuristic`）**: 各位置の昇順 `uint16` top-10 ID を `sets/*.npy` にチャンク保存し、オフラインで 9 要素部分集合の共有度を集計（論文 SHAPE の完全 Shapley 帰属ではないことを明記）
- **欠測・Holdout 保護**: `decode:zh_multi` は欠測として明示（ゼロ埋めしない）。Prefill Holdout 25 チャンクおよび封印済み `decode_prompts.json` 32 件の混入は起動時に拒否。

### 前提環境・データ配置・依存関係
- **CPU のみ（テスト・`preflight`・`verify`・`maps`）**: Python 3.10+ / `numpy`（GPU・PyTorch 不要。遅延 import 設計）
- **GPU（`collect`・`evaluate`）**: PyTorch + CUDA + Triton + `safetensors` + `mistral_common` + sglang FLA（DGX Spark GB10 では `lmsysorg/sglang:qwen4-arm64` コンテナで検証済み）
- **環境変数とデータ配置**:
  - `MODEL_DIR`: 公式 MXFP4 原版（`params.json`, `tekken.json`, `consolidated.safetensors.index.json`, 4 シャード）
  - `WORK_DIR`: `corpus/corpus_manifest.json`、各ドメイン `.npy`、`corpus/decode_prompts.json`（任意で照合用 `results_dev/expert_map.json`）を含む作業ディレクトリ。コーパス不足時は `python build_corpus.py` → `python enrich_tools.py` で再生成し、ハッシュが異なる場合は別 `RUN_DIR` を指定する。
  - `RUN_DIR`: 1 ラン分の出力先（例: `"$WORK_DIR/overnight_v1"`）。

### 実行コマンド契約（リポジトリ直下から実行）

```bash
export MODEL_DIR="/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"
export WORK_DIR="/work"
export RUN_DIR="$WORK_DIR/overnight_v1"

# 1. 事前検査（モデル・tekken・コーパス SHA256・層 ID・ディスク余裕・Holdout 封印確認）
python overnight.py preflight --model-dir "$MODEL_DIR" --work-dir "$WORK_DIR" --out "$RUN_DIR"

# 2. スモーク試走（各ドメイン 1 Prefill チャンク + 1 Decode バッチ + ON/OFF 同値検証）
python overnight.py collect --model-dir "$MODEL_DIR" --work-dir "$WORK_DIR" --out "$WORK_DIR/overnight_smoke" \
  --smoke --verify-equivalence --decode-batch-size 16

# 3. 本番一晩計測（8h 予算・末尾 30m 確保・自動 verify & maps 生成込み）
python overnight.py collect --model-dir "$MODEL_DIR" --work-dir "$WORK_DIR" --out "$RUN_DIR" \
  --budget-seconds 28800 --reserve-seconds 1800 --decode-batch-size 16 --verify-equivalence --resume

# 3b. PARTIAL 終了後の再開（同夜の残予算 vs 翌日の追加予算を明示区別）
python overnight.py collect --model-dir "$MODEL_DIR" --work-dir "$WORK_DIR" --out "$RUN_DIR" \
  --budget-seconds 7200 --reserve-seconds 600 --decode-batch-size 16 --resume --resume-mode same-night
python overnight.py collect --model-dir "$MODEL_DIR" --work-dir "$WORK_DIR" --out "$RUN_DIR" \
  --budget-seconds 14400 --reserve-seconds 1800 --decode-batch-size 16 --resume --resume-mode next-day

# 4. 翌朝の独立検証・候補マップ再生成（CPU のみ・モデル再ロード不要）
python overnight.py verify --run "$RUN_DIR"
python overnight.py maps --run "$RUN_DIR" --keep 480 448 416 384
# 部分データ（PARTIAL）から探索用マップを作る場合のみ明示指定:
# python overnight.py maps --run "$RUN_DIR" --keep 480 448 416 384 --allow-partial

# 5. 独立した選定/評価データでの別枠 KL 実測（GPU）
python overnight.py evaluate --model-dir "$MODEL_DIR" --work-dir "$WORK_DIR" --run "$RUN_DIR" \
  --eval-chunks-json "$WORK_DIR/eval_selection_manifest.json" --out "$RUN_DIR/eval_selection.json"
```

- **終了コード**: `0` = `COMPLETE` / `PASS`、`2` = `PARTIAL`（予算締切または SIGINT/SIGTERM により確定区画まで原子的保存済み・再開可能）、`1` = `FAILED`。

### DGX Spark GB10 1 台での実測結果（[`analysis/overnight_v1/`](analysis/overnight_v1/)）

- **完了状態**: `COMPLETE`（exit `0`）、全 **501,696 位置**（237 Prefill チャンク + 4 Decode バッチ）、総壁時計 **`1,907.0 秒`（31.8 分 / 8 時間予算の 6.6%）**
  - モデルロード `394.7 s`、GPU forward `1,446.9 s`、GPU 常駐 `54.08 GiB` / ピーク `58.24 GiB`（OS 空き `52.39 GiB` / `121.69 GiB`、Swap `0.94 GiB`）、保存サイズ `1.3 GiB`
  - 翌朝想定の **CPU 単独再実行（モデル非ロード）**: `verify` **`3.66 秒`**（全不変条件・全 241 `sets/*.npy` SHA256 合格）、`maps --keep 480 448 416 384` **`28.90 秒`**（全 24 マップ＋9-subset 索引＋レポート再生成）
- **実機 ON/OFF 同値検証**: 固定プローブで `prefill_routes_exact_match = true`, `prefill_max_abs_logit_diff = 0.0`, `fixed_seed_decode_exact_match = true`（完全ビット一致）
- **指標間の構造的差異（実測 Spearman 相関）**:
  - **Freq vs REAP**: `0.907–0.942`（高相関）
  - **Freq vs RAZOR (`latent_proxy`)**: **`0.077–0.264`**（ほぼ直交：`prefill:zh_multi` `0.0768`, `decode:ja` `0.1094`）
  - **REAP vs RAZOR (`latent_proxy`)**: `0.432–0.663`（中程度の相関）
  - **768 次元 `latent_proxy` vs post-RMSNorm+`up_proj` 3072 次元の較正**（全 28 層 × 640 標本 = `17,920` 標本）: 層平均 Spearman **`0.8210`** (`0.618–0.923`)、Pearson `0.7282`
- **9-subset オフライン索引（`cooccurrence_9subset_heuristic`）**: 全 28 層平均で一意 10-set 比率 **`0.91154`**（中間層は最大 `0.9788`）、共有 9-subset 比率 **`0.03199`** と希薄であり、単体での主指標には識別力が不足することを確認。
- **複合剪定ポリシーの実測挙動（[`analysis/overnight_v1/report.md`](analysis/overnight_v1/report.md)）**:
  - 既定ポリシー（9 区分 × 3 指標のいずれかで上位 10% なら保護、RAZOR 支持数 `<32` は棄権、指標間スプレッド `>0.35` は境界候補へ分離、未検証の強制埋め禁止）では、全 `14,336` 枠が **保護 `9,376` / 棄権 `60` / 境界対立 `4,761` / 非対立安全削除 `139`（全会一致下位25%: `2` + 合意: `137`）** に分割され、複合マップは `BUDGET_UNREACHED`（達成保持 `14,197` / 削減 `-0.43 GiB`）を正直に報告。単一指標（`hybrid_freq`, `reap_only`, `razor_only`）は全 4 予算で `REACHED`（`K=448` で `razor_only` と `hybrid_freq_layerwise` は 1,792 削除枠のうち `1,169` 枠が不一致）。
  - 同予算比較用ポリシー [`policies/same_budget_v1.json`](policies/same_budget_v1.json) を用いた CPU 再生成（14.5 秒・モデル再ロード不要）により、全 6 手法を同一削減枠（`480/448/416/384`）で揃えて検証。
  - なお、旧 `results_dev/expert_map.json`（`batch_size=4` 採取）と本 `overnight_v1`（`batch_size=1` 採取）のカウント照合では、トークン数は完全一致しつつ BF16 バッチ丸め差に起因する境界タイの微差（総訪問数の約 0.3%）が観測されました。

### P2 選定・境界入れ替え探索・新規未見 KL（正規ツール形式分離）・128 問実生成・物理圧縮実測（[`analysis/p2_eval_v1/`](analysis/p2_eval_v1/)）

既存 Dev / 公開 Holdout 全 262 チャンク（8,380 箇所の 64-token 窓）と **重複 0 件** を検証した新規データセット（[`build_fresh_eval.py`](build_fresh_eval.py) / [`eval_p2_and_tasks.py`](eval_p2_and_tasks.py)）上で、DGX Spark GB10 による全 4 段階の最終実測を完了しました（詳細: [`analysis/p2_eval_v1/p2_and_eval_report.md`](analysis/p2_eval_v1/p2_and_eval_report.md)）：

- **Stage A（P2 選定 Split 20,470 位置＋境界スワップ探索）**: [`stage_a.json`](analysis/p2_eval_v1/stage_a.json)。境界候補 32 枠×6 試行の入れ替え探索により `composite_gram_layerwise_k448` の Official-5 KL が `0.29797 → 0.28788` へ改善（4 採択 / 2 ロールバック）。
- **Stage B（封印済み新規未見 Fresh KL 36,846 位置、`tools_official` vs `tools_legacy` 分離）**: [`stage_b.json`](analysis/p2_eval_v1/stage_b.json)。
  - **`K=448` (-5.58 GiB)**: 自然 4 分野（`ja/code/en_math/zh_multi`）最良は **`reap_only_layerwise` (`KL 0.06938`)**、`tools_official`（公式 `mistral_common` v15 形式）最良は **`hybrid_freq_layerwise` (`1.07625`, 旧簡易テンプレート `tools_legacy` は `1.41180`)**。`composite_gram` (`0.08005`) は `composite_no_gram` (`0.08400`) を上回り、`boundary_refined_k448` も未見データで汎化改善（Off-5 KL `0.32284 → 0.31587`）。無重み RAZOR RMS 単体は `0.14555`（2 倍悪化）。
  - **`K=416` (-8.37 GiB)**: **`composite_gram_layerwise` が自然 4 分野最良（`KL 0.11939`, `Freq` 比 `-9.4%`）**。
  - **`K=384` (-11.16 GiB, 25% 剪定)**: **`composite_gram_layerwise` が自然 4 分野最良（`KL 0.17890`, `Freq` 比 `-8.4%`, `REAP` 比 `-9.6%`）** — 高削減率ほど HOPE 符号付き Gram 相互作用の優位が拡大。
- **Stage C（公式 Mistral v15 実生成 128 問 = 32×4 分野、貪欲）＋ `max_new_tokens=1024` 追試（[`replication_1024_report.md`](analysis/p2_eval_v1/replication_1024_report.md)）**:
  - 初回 `max_new_tokens=320` では 21 問で `[THINK]` 途中打ち切りが生じ、`baseline 87.5% → K=448 89.1%` の見かけの逆転が生じたため、`max_new_tokens=1024` で全打ち切り 21 問＋対照 11 問を追試（対照 11 問の再現一致 100%）。
  - **打ち切り解消後の確定 128 問結果（見かけの性能向上は完全消失）**:
    - `baseline_512`（無剪定）: **`96.9%` (124/128)** — `ja 93.8%`, `code 96.9%`, `en_math 96.9%`, `tools_official 100.0%`（trunc `0.8%`）
    - **`hybrid_freq_layerwise_k448` / `composite_gram_layerwise_k448`** (-5.58 GiB): **`96.1%` (123/128, `-0.8 pt`, 0 勝 1 敗, 非打ち切り反転 `0 件`)**
    - `reap_only_layerwise_k448` (-5.58 GiB): **`96.1%` (123/128, `-0.8 pt`, 1 勝 2 敗, 非打ち切り反転 `1 件`)**
  - **高剪定域ストレス試験（最難 21 問＋対照 11 問、`max_new_tokens=1024`）**: 対照 11 問は `K=384`（25% 剪定）まで全構成 `100%` を維持する一方、長思考 21 問では剪定が深まるほど **`[THINK]` 思考長の膨張・過思考打ち切り** が支配的劣化要因となることを確認（平均長 `316.7 → 337.9 (K=448) → 404.4 (K=416) → 491.2 (K=384)`、打ち切り率 `3.1% → 6.2% → 18.8%`）。※`N=32`/分野は 1 pt 非劣性認証には検出力不足のため `INCONCLUSIVE_UNDERPOWERED` と明記。
- **Stage D（非破壊インメモリ物理圧縮実測 `K=448`, 1,792 枠削除）**:
  - **実測 GPU VRAM**: `54.08 GiB → 48.492 GiB`（**実測削減 `-5.588 GiB`** vs 重み見積 `-5.578 GiB`）、**マスク推論 vs 物理圧縮の最大ロジット差 `0.000000e+00`（完全ビット一致）**
  - **実測速度（`top-10` 固定）**: Prefill `810.8 → 831.1 tok/s`（`+2.5%`）、Decode `21.11 → 21.73 tok/s`（`+2.9%`）。

---

## 同梱ファイル一覧

### 実測ルーティング地図データ
- [`results/expert_map.json`](results/expert_map.json) — `route_map.py` 出力（全体・フェーズ別・ドメイン別・フェーズ×ドメイン別の全 28 層 × 512 枠カウント、0観測・低頻度IDs、マニフェスト行単位の累積カバレッジ）
- [`results/expert_counts.tsv`](results/expert_counts.tsv) — 同じ集計のタブ区切り明細表（生ヒット数・トークン数・層内比率）
- [`analysis/expert_counts.txt`](analysis/expert_counts.txt) — `layer_id c0 c1 ... c511` 形式の生ヒット数表（Abyss 等への流用互換）
- [`analysis/cold_experts_summary.json`](analysis/cold_experts_summary.json) — 0 ヒット・100 ヒット未満一覧、全 28 層 Gini / パーセンタイル統計、Prefill vs Decode 相関
- [`analysis/DOMAIN_LOCALIZATION_JA.md`](analysis/DOMAIN_LOCALIZATION_JA.md) / [`analysis/DOMAIN_LOCALIZATION.md`](analysis/DOMAIN_LOCALIZATION.md) / [`analysis/domain_localization.json`](analysis/domain_localization.json) / [`analysis/domain_localization_heatmap.svg`](analysis/domain_localization_heatmap.svg) — 全 28 層×5 ドメイン局在地図（JSD/NMI・専任占有率・`full_attention` vs `linear_attention` 比較・ID 一様性検定・ベクターヒートマップ）
- [`analysis/holdout_coverage_report.json`](analysis/holdout_coverage_report.json) — Holdout 10% ＆ Decode に対するカバー率曲線・MXFP4 VRAM 削減見積もり・コーパス概要
- [`analysis/keep_{480,448,416,384,320}_balanced.json`](analysis/) / [`analysis/unused_{32,64,96,128,192}_per_layer.json`](analysis/) — Dev 90% Prefill ドメイン均等ランキングに基づく候補一覧
- [`analysis/pruning_kl_report.json`](analysis/pruning_kl_report.json) / [`analysis/hybrid_maps/`](analysis/hybrid_maps/) — Prefill+Decode 合成（一律・層別）マップ 8 種および全 18,423 位置 Held-out KL / Top-1 / Top-5 / NLL 実測レポート
- [`analysis/overnight_v1/`](analysis/overnight_v1/) — 一晩単一走査（全 501,696 位置・DGX Spark 実測）の軽量サマリ一式（`preflight.json`, `run.json`, `verify.json`, `report.json`, `report.md`, `policy.json`；本文・トークン ID・絶対パスなし）
- [`metadata/layer_id_mapping.json`](metadata/layer_id_mapping.json) — MoE 配列軸 (0–27) ↔ vLLM デコーダブロック番号 (3–37) ↔ チェックポイント副層番号 (5–66) ↔ ミキサ種別 (`full_attention` / `linear_attention`) 対応表
- [`metadata/corpus_manifest.json`](metadata/corpus_manifest.json) — コーパス出典・トークン数・全 262 チャンクの SHA256 ハッシュ（本文なし）

### 採取・集計・検証ツール
- [`route_map.py`](route_map.py) / [`unpack_vllm.py`](unpack_vllm.py) / [`test_route_map.py`](tests/test_route_map.py) — 同梱のルーティング集計キット本体とテスト
- [`ml5_capture.py`](ml5_capture.py) / [`test_ml5_capture.py`](tests/test_ml5_capture.py) — Mistral 5 Nano MXFP4 忠実 PyTorch/Triton 採取エンジン（GB10 SM121 等で動作・任意 collector 接続対応）と数学的一致性テスト
- [`eval_pruning_kl.py`](eval_pruning_kl.py) — バッチ化 `decode_dev` 採取＋Prefill/Decode 合成・層別マップ生成＋物理剪定等価 Held-out KL/NLL 実測ランナー
- [`overnight.py`](overnight.py) / [`overnight_collector.py`](overnight_collector.py) / [`overnight_store.py`](overnight_store.py) / [`overnight_verify.py`](overnight_verify.py) / [`overnight_maps.py`](overnight_maps.py) / [`test_overnight.py`](tests/test_overnight.py) — 一晩単一走査・多指標（Freq/REAP/HOPE-Gram/RAZOR-latent_proxy/9-subset）採取・原子的保存/再開・CPU 検証・CPU 複合剪定マップ生成 CLI および CPU 合成テストスイート
- [`analyze_routing_map.py`](analyze_routing_map.py) — `route_map.py` 出力から holdout カバレッジ曲線・VRAM 見積もり・候補 JSON を生成
- [`analyze_domain_localization.py`](analyze_domain_localization.py) / [`test_domain_localization.py`](tests/test_domain_localization.py) — 全 MoE 層のドメイン局在解析（JSON・SVG ヒートマップ・日英レポート自動生成）と単体テスト
- [`build_corpus.py`](build_corpus.py) / [`enrich_tools.py`](enrich_tools.py) — 公開データセットからの 536K トークン多ドメインコーパス構築スクリプト
- [`CAPTURE_JA.md`](docs/CAPTURE_JA.md) / [`KIT_README.md`](docs/KIT_README.md) — 採取仕様書・キット原仕様

---

## 検証・再集計コマンド

[単体テスト一覧](tests/)には、[P2 評価とタスク処理のテスト](tests/test_p2_and_tasks.py)も含みます。

```bash
# リポジトリ直下から tests/ の全単体テストを実行（CPU のみで実行可能）
python -m unittest -v

# 採取済みマニフェストからの再集計例
python route_map.py manifest_all.jsonl results_new --experts 512 --top-k 10 --low-hits 100
```

## ライセンス

Apache License 2.0（[`LICENSE`](LICENSE) 参照）。実測対象チェックポイントのライセンスは `mistralai/NemoChonk-Nano-95B-A7B-Preview` の公式ライセンスに従います。
